// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections.Concurrent;
using System.Globalization;
using System.Runtime.CompilerServices;

namespace Idrak.Abstraction;

/// <summary>
/// Plain integer types as stores of real values. An integer type (<see cref="ElementType.IsInteger"/>: int4, int2, int16,
/// uint8, one an app registers) holds whole numbers and no scale, so a key, a weight or an activation put in it as it is
/// would be rounded to 0 or 1. Named for such values it is stored in its scaled form instead: blocks of
/// <see cref="DefaultValues"/> codes after the block's own float32 scale (a signed type), or its smallest value and scale
/// (an unsigned one). The scaled form is an ordinary element type, described once for every device
/// (<see cref="ElementType.Decoder"/>, <see cref="ElementType.Encoder"/>), so nothing that reads a type knows about scales.
/// Its name says the block, "int4_x32", and is found by it (<see cref="ElementTypes.Find"/>), so a run picks another block by
/// name ("int4_x128") with no other setting.
/// </summary>
public static class ScaledTypes
{
    // By type, not by name: an app may register another type over a name.
    private static readonly ConditionalWeakTable<ElementType, ConcurrentDictionary<int, ElementType>> Made = [];

    private static int s_values = 32;

    /// <summary>The codes one scale covers when a name gives no block: 32 unless the app sets it.</summary>
    /// <exception cref="ArgumentOutOfRangeException">Below 1.</exception>
    public static int DefaultValues
    {
        get => s_values;
        set
        {
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(value);
            s_values = value;
        }
    }

    /// <summary>Whether <paramref name="type"/> stores whole numbers only, so real values need its scaled form.</summary>
    public static bool NeedsScale(ElementType type)
    {
        ArgumentNullException.ThrowIfNull(type);
        return type.IsInteger && type.Scales is null;
    }

    /// <summary>
    /// The scaled form of the integer type <paramref name="type"/>, <paramref name="values"/> codes a block
    /// (<see cref="DefaultValues"/> when 0): the same instance for the same type and block.
    /// </summary>
    /// <exception cref="ArgumentException">Not an integer type of 2 to 16 bits (1 to 16 unsigned): a wider one takes no less than float32.</exception>
    public static ElementType Of(ElementType type, int values = 0)
    {
        ArgumentNullException.ThrowIfNull(type);
        ArgumentOutOfRangeException.ThrowIfNegative(values);
        if (Refusal(type) is { } why)
        {
            throw new ArgumentException(why, nameof(type));
        }

        return Made.GetValue(type, static _ => new()).GetOrAdd(values == 0 ? DefaultValues : values, static (count, integer) => Make(integer, count), type);
    }

    /// <summary>The scaled form a name asks for ("int4_x64": int4 with a scale for each 64 values), or null when it is no such name.</summary>
    public static ElementType? Find(ReadOnlySpan<char> name)
    {
        name = name.Trim();
        int at = name.LastIndexOf("_x", StringComparison.OrdinalIgnoreCase);
        return at > 0 && int.TryParse(name[(at + 2)..], NumberStyles.None, CultureInfo.InvariantCulture, out int values) && values > 0
            && ElementTypes.Find(name[..at]) is { } type && Refusal(type) is null ? Of(type, values) : null;
    }

    // The scaled form real values named for `type` are stored in: the version of it an app registered by its name, else the made one.
    internal static ElementType Registered(ElementType type) => ElementTypes.Registered(Of(type));

    // Why real values cannot go in `type` with a scale, or null when they can.
    internal static string? Refusal(ElementType type)
    {
        if (!NeedsScale(type))
        {
            return $"{type.Name} is not a plain integer type: it is stored as it is.";
        }

        int least = type.IsSigned ? 2 : 1;
        return type.BlockBits < least || type.BlockBits > 16
            ? string.Create(CultureInfo.InvariantCulture, $"{type.Name} holds whole numbers of {type.BlockBits} bits: with a scale it would take no less than float32 (integers of {least} to 16 bits take one).")
            : null;
    }

    // Codes of `bits` bits one after another from the lowest bit of the words after the scale (and the smallest value).
    private static ElementType Make(ElementType integer, int values)
    {
        int bits = integer.BlockBits, header = integer.IsSigned ? 4 : 8, mask = (1 << bits) - 1;
        bool signed = integer.IsSigned, apart = (bits & (bits - 1)) != 0;       // apart: a code may cross bytes
        int top = signed ? (1 << (bits - 1)) - 1 : mask;

        // Whole words of codes; a code that may cross bytes is read from three, which must be in the block too.
        long end = ((long)values * bits + 7) / 8;
        if (apart)
        {
            end = Math.Max(end, (((long)values - 1) * bits >> 3) + 3);
        }

        int words = checked((int)((end + 3) / 4)), bytes = header + 4 * words;
        return new ElementType
        {
            Name = string.Create(CultureInfo.InvariantCulture, $"{integer.Name}_x{values}"),
            Summary = string.Create(CultureInfo.InvariantCulture, $"{integer.Name} codes, {values} after their {(signed ? "float32 scale" : "smallest value and scale, float32")}"),
            BlockSize = values, BlockBits = checked(8 * bytes), IsSigned = true, Codes = integer,
            Scales = new BlockScales("float32", 1, ZeroPoints: !signed, signed ? "the scale, then the codes" : "the scale, the smallest value, then the codes"),
            Decoder = BlockProgram.Create(values, bytes, (b, i) =>
            {
                var at = i * bits;
                var from = (at >> 3) + header;
                var code = apart ? (b.Byte(from) | (b.Byte(from + 1) << 8) | (b.Byte(from + 2) << 16)) >> (at & 7)
                    : bits == 16 ? b.UInt16(from) : bits == 8 ? b.Byte(from) : b.Byte(from) >> (at & 7);
                return signed ? code.SignExtend(bits).ToFloat() * b.Single(0) : (code & mask).ToFloat() * b.Single(0) + b.Single(4);
            }),
            // The scale from the block's largest value: for caches. Weights stored to stay take a searched scale (BlockWriters.Effort).
            QuickWriting = true,
            Encoder = BlockProgram.CreateEncoder(values, bytes, b =>
            {
                // A NaN or an infinity takes no part in the scale, and is stored as the code of 0 (the smallest value, where the
                // block has one), so it spoils nothing beside it.
                BlockValue low, most, none = b.Float(float.PositiveInfinity);
                var sizes = new BlockValue[values];
                for (int i = 0; i < values; i++)
                {
                    sizes[i] = b.Value(i).Abs();
                }

                if (signed)
                {
                    low = most = b.Float(0f);
                    for (int i = 0; i < values; i++)
                    {
                        most = b.Max(b.Select(sizes[i] < none, sizes[i], low), most);
                    }
                }
                else
                {
                    low = none;
                    var high = b.Float(float.NegativeInfinity);
                    for (int i = 0; i < values; i++)
                    {
                        low = b.Min(low, b.Select(sizes[i] < none, b.Value(i), none));
                        high = b.Max(high, b.Select(sizes[i] < none, b.Value(i), high));
                    }

                    low = b.Select(low < none, low, b.Float(0f));              // no finite value: all 0
                    most = b.Min(b.Max(high - low, b.Float(0f)), b.Float(float.MaxValue));
                }

                // One division a block; a block of equal values (all 0 for a signed type) has scale 0 and codes 0.
                var scale = most / (float)top;
                var inverse = b.Select(b.Float(0f) < most, b.Float(top) / most, b.Float(0f));
                var packed = new BlockValue[words];
                Array.Fill(packed, b.Int(0));
                for (int i = 0; i < values; i++)
                {
                    var value = b.Select(sizes[i] < none, b.Value(i), low);
                    value = signed ? value : value - low;
                    var code = b.Min(b.Max((value * inverse).Round(), b.Int(signed ? -top : 0)), b.Int(top)) & mask;
                    long at = (long)i * bits;
                    int word = (int)(at >> 5), shift = (int)(at & 31);
                    packed[word] |= code << shift;
                    if (shift + bits > 32)
                    {
                        packed[word + 1] |= code >> (32 - shift);
                    }
                }

                return signed ? [scale.AsInt(), .. packed] : [scale.AsInt(), low.AsInt(), .. packed];
            }),
        };
    }
}
