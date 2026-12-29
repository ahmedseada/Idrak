// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Numerics;
using System.Runtime.InteropServices;
using Idrak.Models.Abstractions;

namespace Idrak.Models;

// Weights stored as any registered element type: what the safetensors reader and writer and the module files (.ikw) share.
// Values are encoded and decoded in units, the fewest whole blocks that end on a byte, so the parts of a tensor are
// independent: spread over the threads, through one pooled buffer of bytes, never a second copy of the tensor.
internal static class WeightEncoding
{
    private const int ChunkValues = 1 << 22, Grain = 1 << 16;

    // The values of the fewest whole blocks that end on a byte boundary (int4: 2; a block of whole bytes: the block).
    public static int Unit(ElementType type) => checked(type.BlockSize * (8 / (int)BigInteger.GreatestCommonDivisor(type.BlockBits, 8)));

    // The three formats every tensor of a file may be in, whatever its shape; null for any other type, an app's version of one
    // of these among them.
    public static WeightFormat? PlainFormat(ElementType type) =>
        ReferenceEquals(type, ElementType.Float32) ? WeightFormat.Float32
        : ReferenceEquals(type, ElementType.Float16) ? WeightFormat.Float16
        : ReferenceEquals(type, ElementType.BFloat16) ? WeightFormat.BFloat16
        : null;

    // Whether rows of `columns` values are whole blocks on byte boundaries, as a stored weight's must be.
    public static bool WholeRows(ElementType type, int columns) => columns % type.BlockSize == 0 && (long)columns / type.BlockSize * type.BlockBits % 8 == 0;

    // Whether a tensor of `shape` is saved in `type`: a matrix whose rows are whole blocks. Others stay in a float format.
    public static bool Stores(ElementType type, ReadOnlySpan<int> shape) => shape.Length == 2 && shape[0] > 0 && shape[1] > 0 && WholeRows(type, shape[1]);

    // Whether matrices of the type are saved with a scale per row (integers, whose codes alone hold no fractions).
    public static bool TakesRowScales(ElementType type) => type is { IsInteger: true, BlockSize: 1 };

    // Whether a file saved in `type` is read by the type registered as `registered`: one of its name and block, unless both
    // describe their decoding and it differs.
    public static bool ReadsAs(ElementType type, ElementType registered) => ReferenceEquals(type, registered)
        || registered.BlockSize == type.BlockSize && registered.BlockBits == type.BlockBits && registered.Name.Equals(type.Name, StringComparison.OrdinalIgnoreCase)
            && (type.Decoder is not { } a || registered.Decoder is not { } b || a.Signature == b.Signature);

    // Refuses a type a weight cannot be saved in.
    public static void CheckSaves(ElementType type)
    {
        if (type.FromFloat32 is null)
        {
            throw new NotSupportedException($"The element type {type.Name} has no encoder (ElementType.Encoder, ElementType.Writer or ElementType.FromFloat32), and no general method writes it "
                + $"(BlockWriters, '{BlockWriters.Generic}'): weights are read in it, not saved.");
        }

        if (type.ToFloat32 is null)
        {
            throw new NotSupportedException($"The element type {type.Name} has no conversion to float32 (ElementType.ToFloat32): weights saved in it could not be read back.");
        }

        if (ReferenceEquals(type, ElementType.Bool) || type.IsInteger && (!type.IsSigned || type.BlockSize != 1 || type.BlockBits < 2))
        {
            throw new NotSupportedException($"The element type {type.Name} holds no weights: a weight is saved in a float or block type, or in a signed integer type with a scale per row.");
        }
    }

    // The scale of each row that makes its largest finite magnitude the integer type's largest value (1 for a row of zeros): a NaN
    // or an infinity takes its own code and leaves the others' as they are.
    public static float[] RowScales(float[] values, int columns, ElementType type)
    {
        float largest = (float)type.MaxValue;
        var scales = new float[values.Length / columns];
        HostParallel.For(scales.Length, Math.Max(1, Grain / columns), (first, last) =>
        {
            for (int r = first; r < last; r++)
            {
                float scale = Magnitude(values.AsSpan(r * columns, columns)) / largest;
                scales[r] = scale > 0 ? scale : 1f;
            }
        });
        return scales;
    }

    private static float Magnitude(ReadOnlySpan<float> values)
    {
        float most = 0;
        int i = 0;
        if (values.Length >= Vector<float>.Count)
        {
            Vector<float> max = Vector<float>.Zero, none = new(float.PositiveInfinity);
            for (; i <= values.Length - Vector<float>.Count; i += Vector<float>.Count)
            {
                var size = Vector.Abs(new Vector<float>(values[i..]));
                max = Vector.Max(max, Vector.ConditionalSelect(Vector.LessThan(size, none), size, Vector<float>.Zero));
            }

            for (int k = 0; k < Vector<float>.Count; k++)
            {
                most = Math.Max(most, max[k]);
            }
        }

        for (; i < values.Length; i++)
        {
            most = float.IsFinite(values[i]) ? Math.Max(most, MathF.Abs(values[i])) : most;
        }

        return most;
    }

    // values = values · scale, or (values − zero) · scale.
    public static void Scale(Span<float> values, float scale, float? zero = null)
    {
        int i = 0;
        var by = new Vector<float>(scale);
        if (zero is { } z)
        {
            var from = new Vector<float>(z);
            for (; i <= values.Length - Vector<float>.Count; i += Vector<float>.Count)
            {
                ((new Vector<float>(values[i..]) - from) * by).CopyTo(values[i..]);
            }

            for (; i < values.Length; i++)
            {
                values[i] = (values[i] - z) * scale;
            }

            return;
        }

        for (; i <= values.Length - Vector<float>.Count; i += Vector<float>.Count)
        {
            (new Vector<float>(values[i..]) * by).CopyTo(values[i..]);
        }

        for (; i < values.Length; i++)
        {
            values[i] *= scale;
        }
    }

    // The values (whole units) as `type` to the stream, a chunk at a time; with a scale per row of `columns`, value / scale.
    public static void Write(Stream stream, float[] values, ElementType type, int columns = 0, float[]? rowScales = null)
    {
        var plain = BlockWriters.For(type) is null ? PlainFormat(type) : null; // the codecs write the formats' own bytes, a chosen method its own
        if (plain == WeightFormat.Float32 && BitConverter.IsLittleEndian)
        {
            for (var rest = values.AsSpan(); !rest.IsEmpty;)                  // the values are the stored bytes
            {
                int n = Math.Min(1 << 28, rest.Length);
                stream.Write(MemoryMarshal.AsBytes(rest[..n]));
                rest = rest[n..];
            }

            return;
        }

        var codec = plain is { } format ? WeightCodec.For(format) : null;
        int unit = Unit(type), unitBytes = checked((int)type.ByteCount(unit)), units = values.Length / unit, chunk = Math.Max(1, ChunkValues / unit);
        byte[] bytes = ArrayPool<byte>.Shared.Rent(checked(Math.Max(1, Math.Min(units, chunk)) * unitBytes));
        try
        {
            for (int first = 0; first < units; first += chunk)
            {
                int n = Math.Min(chunk, units - first), start = first;
                HostParallel.For(n, Math.Max(1, Grain / unit), (lo, hi) =>
                {
                    int from = (start + lo) * unit;
                    var part = values.AsSpan(from, (hi - lo) * unit);
                    var target = bytes.AsSpan(lo * unitBytes, (hi - lo) * unitBytes);
                    if (codec is not null)
                    {
                        codec.Encode(part, target);
                    }
                    else if (rowScales is null)
                    {
                        type.Encode(part, target);
                    }
                    else
                    {
                        EncodeScaled(part, from, target, type, columns, rowScales);
                    }
                });
                stream.Write(bytes, 0, n * unitBytes);
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(bytes);
        }
    }

    private static void EncodeScaled(ReadOnlySpan<float> values, int from, Span<byte> target, ElementType type, int columns, float[] rowScales)
    {
        float[] scaled = ArrayPool<float>.Shared.Rent(values.Length);
        try
        {
            for (int k = 0; k < values.Length;)
            {
                int row = (from + k) / columns, n = Math.Min(columns - (from + k) % columns, values.Length - k);
                float scale = rowScales[row];
                var by = new Vector<float>(scale);
                var source = values.Slice(k, n);
                var destination = scaled.AsSpan(k, n);
                int i = 0;
                for (; i <= n - Vector<float>.Count; i += Vector<float>.Count)
                {
                    (new Vector<float>(source[i..]) / by).CopyTo(destination[i..]);
                }

                for (; i < n; i++)
                {
                    destination[i] = source[i] / scale;
                }

                k += n;
            }

            type.Encode(scaled.AsSpan(0, values.Length), target);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(scaled);
        }
    }

    // The stored bytes as float32 (whole blocks, from a unit's start), on every thread for a large part.
    public static unsafe void Decode(ElementType type, ReadOnlySpan<byte> bytes, Span<float> values)
    {
        int unit = Unit(type), units = values.Length / unit;
        if (values.Length < 2 * Grain || units < 2)
        {
            type.Decode(bytes, values);
            return;
        }

        int unitBytes = checked((int)type.ByteCount(unit)), count = values.Length, length = bytes.Length;
        if (length < type.ByteCount(count))
        {
            throw new ArgumentException($"{count} {type.Name} values take {type.ByteCount(count)} bytes; {length} given.", nameof(bytes));
        }

        // The workers cannot capture spans: they read and write the pinned memory through pointers.
        fixed (byte* input = bytes)
        fixed (float* output = values)
        {
            nint source = (nint)input, target = (nint)output;
            HostParallel.For(units, Math.Max(1, Grain / unit), (lo, hi) =>
            {
                long from = (long)lo * unitBytes;
                int start = lo * unit, end = hi == units ? count : hi * unit;   // the last part takes the blocks past the last unit
                type.Decode(new ReadOnlySpan<byte>((byte*)source + from, (int)(length - from)), new Span<float>((float*)target + start, end - start));
            });
        }
    }
}
