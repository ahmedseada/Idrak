// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;

namespace Idrak.Abstraction.Devices;

/// <summary>Rounding to bfloat16, shared by the devices and the packed bfloat16 weights.</summary>
internal static class BFloat16Bits
{
    /// <summary>A value's bfloat16 bits (round to nearest, ties to even; NaN stays NaN).</summary>
    public static ushort Round(float value)
    {
        uint bits = BitConverter.SingleToUInt32Bits(value);
        if (float.IsNaN(value))
        {
            return (ushort)((bits >> 16) | 0x40);
        }

        return (ushort)((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
    }

    /// <summary><see cref="Round(float)"/> of each value, whole vectors at a time with a scalar tail.</summary>
    public static void Round(ReadOnlySpan<float> values, Span<ushort> bits)
    {
        bits = bits[..values.Length];
        int i = 0, lanes = Vector<float>.Count;
        for (; i <= values.Length - 2 * lanes; i += 2 * lanes)
        {
            Vector.Narrow(High(new Vector<float>(values[i..])), High(new Vector<float>(values[(i + lanes)..]))).CopyTo(bits[i..]);
        }

        for (; i < values.Length; i++)
        {
            bits[i] = Round(values[i]);
        }

        static Vector<uint> High(Vector<float> value)
        {
            var word = Vector.AsVectorUInt32(value);
            var high = Vector.ShiftRightLogical(word, 16);
            return Vector.ConditionalSelect(Vector.AsVectorUInt32(Vector.Equals(value, value)),
                Vector.ShiftRightLogical(word + new Vector<uint>(0x7FFF) + (high & Vector<uint>.One), 16), high | new Vector<uint>(0x40));
        }
    }
}
