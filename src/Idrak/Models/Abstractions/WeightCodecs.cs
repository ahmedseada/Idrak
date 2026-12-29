// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Numerics;

namespace Idrak.Models.Abstractions;

/// <summary>
/// How one <see cref="WeightFormat"/> stores float values in a weights file (little-endian, whole tensors at a time, so
/// saving and loading make one call per tensor). The formats are part of the file layout (the byte after each shape), so
/// the set is fixed; each format's encoding lives in its own codec instead of a branch per value.
/// </summary>
public abstract class WeightCodec
{
    private static readonly WeightCodec[] Codecs = [new Float32Codec(), new Float16Codec(), new BFloat16Codec()];

    // Only the codecs of the file layout's formats exist.
    private protected WeightCodec()
    {
    }

    /// <summary>The codec of <paramref name="format"/>; a format byte no codec knows is a damaged or newer file.</summary>
    public static WeightCodec For(WeightFormat format) => (uint)format < (uint)Codecs.Length ? Codecs[(int)format]
        : throw new InvalidDataException($"Unknown weight format {(int)format}.");

    /// <summary>Bytes per stored value.</summary>
    public abstract int BytesPerValue { get; }

    /// <summary>Writes <paramref name="values"/> into <paramref name="bytes"/> (<see cref="BytesPerValue"/> each).</summary>
    public abstract void Encode(ReadOnlySpan<float> values, Span<byte> bytes);

    /// <summary>Reads <paramref name="values"/>.Length values from <paramref name="bytes"/>.</summary>
    public abstract void Decode(ReadOnlySpan<byte> bytes, Span<float> values);

    private sealed class Float32Codec : WeightCodec
    {
        public override int BytesPerValue => 4;

        public override void Encode(ReadOnlySpan<float> values, Span<byte> bytes)
        {
            if (BitConverter.IsLittleEndian)
            {
                System.Runtime.InteropServices.MemoryMarshal.AsBytes(values).CopyTo(bytes);   // the stored bytes as they are
                return;
            }

            for (int i = 0; i < values.Length; i++)
            {
                BinaryPrimitives.WriteSingleLittleEndian(bytes[(i * 4)..], values[i]);
            }
        }

        public override void Decode(ReadOnlySpan<byte> bytes, Span<float> values) => StoredFloats.ReadFloat32(bytes, values);
    }

    private sealed class Float16Codec : WeightCodec
    {
        public override int BytesPerValue => 2;

        public override void Encode(ReadOnlySpan<float> values, Span<byte> bytes)
        {
            for (int i = 0; i < values.Length; i++)
            {
                BinaryPrimitives.WriteHalfLittleEndian(bytes[(i * 2)..], (Half)values[i]);
            }
        }

        public override void Decode(ReadOnlySpan<byte> bytes, Span<float> values) => StoredFloats.WidenFloat16(bytes, values);
    }

    // Rounds to nearest even; NaN stays NaN.
    private sealed class BFloat16Codec : WeightCodec
    {
        public override int BytesPerValue => 2;

        public override void Encode(ReadOnlySpan<float> values, Span<byte> bytes)
        {
            int i = 0;
            if (BitConverter.IsLittleEndian)
            {
                // Two vectors of values into one of 16-bit ones; the scalar loop below gives the same bits.
                var halves = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, ushort>(bytes);
                for (; i <= values.Length - Vector<ushort>.Count; i += Vector<ushort>.Count)
                {
                    Vector.Narrow(Round(values[i..]), Round(values[(i + Vector<uint>.Count)..])).CopyTo(halves[i..]);
                }
            }

            for (; i < values.Length; i++)
            {
                uint bits = BitConverter.SingleToUInt32Bits(values[i]);
                ushort b16 = float.IsNaN(values[i]) ? (ushort)0x7FC0 : (ushort)((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
                BinaryPrimitives.WriteUInt16LittleEndian(bytes[(i * 2)..], b16);
            }
        }

        // A vector of values as bfloat16 bits in the low half of each lane.
        private static Vector<uint> Round(ReadOnlySpan<float> values)
        {
            var v = new Vector<float>(values);
            var bits = Vector.AsVectorUInt32(v);
            var rounded = Vector.ShiftRightLogical(bits + new Vector<uint>(0x7FFFu) + (Vector.ShiftRightLogical(bits, 16) & Vector<uint>.One), 16);
            return Vector.ConditionalSelect(Vector.AsVectorUInt32(Vector.Equals(v, v)), rounded, new Vector<uint>(0x7FC0u));
        }

        public override void Decode(ReadOnlySpan<byte> bytes, Span<float> values) => StoredFloats.WidenBFloat16(bytes, values);
    }
}
