// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Numerics;
using System.Runtime.InteropServices;
using Idrak.Abstraction.Formats;
using Idrak.Models.Abstractions;

namespace Idrak.Models;

// Weights stored as any registered element type: what the safetensors reader and writer and the module files (.ikw) share.
// Values are encoded and decoded in units, the fewest whole blocks that end on a byte, so the parts of a tensor are
// independent: spread over the threads, a piece of rows at a time (ComputeResources.WeightPieceBytes), never a second copy
// of the tensor.
internal static class WeightEncoding
{
    private const int Grain = 1 << 16;                                      // the fewest values worth a thread of their own

    // The values of the fewest whole blocks that end on a byte boundary (int4: 2; a block of whole bytes: the block).
    public static int Unit(ElementType type) => checked(type.BlockSize * (8 / (int)BigInteger.GreatestCommonDivisor(type.BlockBits, 8)));

    // The three formats every tensor of a file may be in, whatever its shape; null for any other type.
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

    // Whether bytes stored as `stored` are bytes of `target`: the same type, or one registered again that reads them alike
    // (its block and its decoder, or its conversion, the same).
    public static bool Same(ElementType stored, ElementType target) => ReferenceEquals(stored, target)
        || stored.BlockSize == target.BlockSize && stored.BlockBits == target.BlockBits && stored.IsInteger == target.IsInteger
            && (stored.Decoder, target.Decoder) switch
            {
                ({ } a, { } b) => a.Signature == b.Signature,
                (null, null) => stored.ToFloat32 is { } convert && convert == target.ToFloat32,
                _ => false,
            };

    // Whether a file saved in `type` is read by the type registered as `registered`: one of its name and block, unless both
    // describe their decoding and it differs.
    public static bool ReadsAs(ElementType type, ElementType registered) => ReferenceEquals(type, registered)
        || registered.BlockSize == type.BlockSize && registered.BlockBits == type.BlockBits && registered.Name.Equals(type.Name, StringComparison.OrdinalIgnoreCase)
            && (type.Decoder is not { } a || registered.Decoder is not { } b || a.Signature == b.Signature);

    // Refuses a type a weight cannot be saved in; `copied`: one whose stored bytes may be copied needs no encoder.
    public static void CheckSaves(ElementType type, bool copied = false)
    {
        if (type.FromFloat32 is null && !copied)
        {
            throw new NotSupportedException($"The element type {type.Name} has no encoder (ElementType.FromFloat32): weights are read in it, not saved.");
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

    // The scale of each row that makes its largest magnitude the integer type's largest value (1 for a row of zeros).
    private static unsafe void RowScales(ReadOnlySpan<float> values, int columns, ElementType type, Span<float> scales)
    {
        float largest = (float)type.MaxValue;
        fixed (float* input = values)
        fixed (float* output = scales)
        {
            nint source = (nint)input, target = (nint)output;
            HostParallel.For(scales.Length, Math.Max(1, Grain / columns), (first, last) =>
            {
                for (int r = first; r < last; r++)
                {
                    float scale = Magnitude(new ReadOnlySpan<float>((float*)source + (long)r * columns, columns)) / largest;
                    ((float*)target)[r] = scale > 0 && float.IsFinite(scale) ? scale : 1f;
                }
            });
        }
    }

    // The same of a tensor's every row, read a piece at a time.
    public static float[] RowScales(SavedTensor tensor, ElementType type)
    {
        var scales = new float[tensor.Rows];
        ReadPieces(tensor, (first, values) => RowScales(values, tensor.Columns, type, scales.AsSpan(first, values.Length / tensor.Columns)));
        return scales;
    }

    private delegate void Piece(int firstRow, ReadOnlySpan<float> values);

    // Every row of a tensor a piece at a time, in place where its values lie in host memory, else through one pooled buffer.
    private static void ReadPieces(SavedTensor tensor, Piece take)
    {
        int rows = tensor.Rows, columns = tensor.Columns;
        if (rows == 0 || columns == 0)
        {
            return;
        }

        int piece = ComputeResources.WeightPieceRows((long)columns * sizeof(float), rows);
        float[]? buffer = null;
        try
        {
            for (int first = 0; first < rows; first += piece)
            {
                int n = Math.Min(piece, rows - first);
                var values = tensor.RowsInPlace(first, n);
                if (values.IsEmpty)
                {
                    buffer ??= ArrayPool<float>.Shared.Rent(checked(Math.Min(piece, rows) * columns));
                    var read = buffer.AsSpan(0, n * columns);
                    tensor.ReadRows(first, n, read);
                    values = read;
                }

                take(first, values);
            }
        }
        finally
        {
            if (buffer is not null)
            {
                ArrayPool<float>.Shared.Return(buffer);
            }
        }
    }

    private static float Magnitude(ReadOnlySpan<float> values)
    {
        float most = 0;
        int i = 0;
        if (values.Length >= Vector<float>.Count)
        {
            var max = Vector<float>.Zero;
            for (; i <= values.Length - Vector<float>.Count; i += Vector<float>.Count)
            {
                max = Vector.Max(max, Vector.Abs(new Vector<float>(values[i..])));
            }

            for (int k = 0; k < Vector<float>.Count; k++)
            {
                most = Math.Max(most, max[k]);
            }
        }

        for (; i < values.Length; i++)
        {
            most = Math.Max(most, MathF.Abs(values[i]));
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

    // A tensor's values as `type` to the file, a piece of rows at a time. rowScales: a scale per row the values are divided by,
    // or null; with `fill` they are computed here, as each piece is read, and are complete when this returns.
    public static void Write(PieceWriter file, SavedTensor tensor, ElementType type, float[]? rowScales = null, bool fill = false)
    {
        int columns = tensor.Columns;
        bool same = PlainFormat(type) == WeightFormat.Float32 && BitConverter.IsLittleEndian;
        ReadPieces(tensor, (first, values) =>
        {
            if (same)
            {
                file.Write(MemoryMarshal.AsBytes(values));                    // the values are the stored bytes
                return;
            }

            if (fill)
            {
                RowScales(values, columns, type, rowScales.AsSpan(first, values.Length / columns));
            }

            int length = checked((int)type.ByteCount(values.Length));
            byte[] bytes = file.Rent(length);
            try
            {
                Encode(values, type, bytes.AsSpan(0, length), columns, rowScales, first);
            }
            catch
            {
                PieceWriter.Return(bytes);
                throw;
            }

            file.Write(bytes, length);
        });
    }

    // A tensor's stored bytes to the file as they are, a piece of rows at a time.
    public static void Copy(PieceWriter file, SavedTensor tensor)
    {
        long rowBytes = tensor.StoredType!.ByteCount(tensor.Columns);
        int rows = tensor.Rows, piece = ComputeResources.WeightPieceRows(rowBytes, rows);
        for (int first = 0; first < rows && rowBytes > 0; first += piece)
        {
            int n = Math.Min(piece, rows - first), length = checked((int)(n * rowBytes));
            byte[] bytes = file.Rent(length);
            try
            {
                tensor.ReadStoredRows(first, n, bytes.AsSpan(0, length));
            }
            catch
            {
                PieceWriter.Return(bytes);
                throw;
            }

            file.Write(bytes, length);
        }
    }

    // Values (whole units) as `type`, on every thread; with rowScales, those of rows firstRow.. of `columns`, value / scale.
    private static unsafe void Encode(ReadOnlySpan<float> values, ElementType type, Span<byte> bytes, int columns, float[]? rowScales, int firstRow)
    {
        var codec = PlainFormat(type) is { } format ? WeightCodec.For(format) : null;
        int unit = Unit(type), unitBytes = checked((int)type.ByteCount(unit)), units = values.Length / unit;
        fixed (float* input = values)
        fixed (byte* output = bytes)
        {
            nint source = (nint)input, target = (nint)output;
            HostParallel.For(units, Math.Max(1, Grain / unit), (lo, hi) =>
            {
                int from = lo * unit;
                var part = new ReadOnlySpan<float>((float*)source + from, (hi - lo) * unit);
                var encoded = new Span<byte>((byte*)target + (long)lo * unitBytes, (hi - lo) * unitBytes);
                if (codec is not null)
                {
                    codec.Encode(part, encoded);
                }
                else if (rowScales is null)
                {
                    type.Encode(part, encoded);
                }
                else
                {
                    EncodeScaled(part, from, encoded, type, columns, rowScales.AsSpan(firstRow));
                }
            });
        }
    }

    private static void EncodeScaled(ReadOnlySpan<float> values, int from, Span<byte> target, ElementType type, int columns, ReadOnlySpan<float> rowScales)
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

    // Rows first.. of a tensor's stored bytes as float32, scaled as `scaling` lays them out.
    public static void DecodeRows(SavedTensor tensor, ElementType type, StoredScaling? scaling, int first, int count, Span<float> destination)
    {
        if (destination.IsEmpty)
        {
            return;
        }

        if (ReferenceEquals(type, ElementType.Float32) && BitConverter.IsLittleEndian)
        {
            tensor.ReadStoredRows(first, count, MemoryMarshal.AsBytes(destination));
        }
        else
        {
            int length = checked((int)(count * type.ByteCount(tensor.Columns)));
            byte[] bytes = ArrayPool<byte>.Shared.Rent(length);
            try
            {
                tensor.ReadStoredRows(first, count, bytes.AsSpan(0, length));
                Decode(type, bytes.AsSpan(0, length), destination);
            }
            finally
            {
                ArrayPool<byte>.Shared.Return(bytes);
            }
        }

        if (scaling is not null)
        {
            ScaleRows(destination, tensor.Columns, first, scaling);
        }
    }

    // values (rows first.. of `columns`) = (value − zero) · scale, each run of values with one scale at a time.
    private static unsafe void ScaleRows(Span<float> values, int columns, int first, StoredScaling scaling)
    {
        var (scales, zeros, layout) = scaling;
        fixed (float* pinned = values)
        {
            nint at = (nint)pinned;
            HostParallel.For(values.Length / columns, Math.Max(1, Grain / columns), (r0, r1) =>
            {
                for (int r = r0; r < r1; r++)
                {
                    var row = new Span<float>((float*)at + (long)r * columns, columns);
                    for (int c = 0, n; c < columns; c += n)
                    {
                        int i = layout.IndexOf(first + r, c);
                        n = Math.Min(layout.BlockColumns, columns - c);
                        Scale(row.Slice(c, n), scales[i], zeros?[i]);
                    }
                }
            });
        }
    }

    // The stored bytes as float32 (whole blocks, from a unit's start), on every thread for a large part.
    public static void Decode(ElementType type, ReadOnlySpan<byte> bytes, Span<float> values)
    {
        if (!BitConverter.IsLittleEndian && PlainFormat(type) is { } format)
        {
            WeightCodec.For(format).Decode(bytes, values);                    // little-endian on every machine
            return;
        }

        HostParallel.Decode(type, bytes, values);
    }
}

// Writes a file's pieces in order, the next one made while the last is written: at most two of them are held.
internal sealed class PieceWriter(Stream stream) : IDisposable
{
    private const int Small = 1 << 18;                                      // written at once: not worth handing to another thread

    private Task? _writing;

    // A buffer to fill and give to Write (which returns it to the pool), or to Return.
    public byte[] Rent(int length) => ArrayPool<byte>.Shared.Rent(Math.Max(1, length));

    public static void Return(byte[] buffer) => ArrayPool<byte>.Shared.Return(buffer);

    // Writes the first `length` bytes of a rented buffer, which it takes.
    public void Write(byte[] buffer, int length)
    {
        try
        {
            Finish();
            if (length <= Small)
            {
                stream.Write(buffer, 0, length);
            }
        }
        catch
        {
            Return(buffer);
            throw;
        }

        if (length <= Small)
        {
            Return(buffer);
            return;
        }

        _writing = Task.Run(() =>
        {
            try
            {
                stream.Write(buffer, 0, length);
            }
            finally
            {
                Return(buffer);
            }
        });
    }

    // Writes bytes from where they lie: written when this returns.
    public void Write(ReadOnlySpan<byte> bytes)
    {
        Finish();
        stream.Write(bytes);
    }

    // The next piece goes to `position` of the file (one that seeks).
    public void MoveTo(long position)
    {
        Finish();
        if (stream.Position != position)
        {
            stream.Position = position;
        }
    }

    // Waits for the piece being written; its error is thrown here.
    public void Finish()
    {
        if (_writing is { } writing)
        {
            _writing = null;
            writing.GetAwaiter().GetResult();
        }
    }

    // Waits for the piece being written, whose error is lost here: the writer calls Finish when all went well.
    public void Dispose()
    {
        try
        {
            Finish();
        }
        catch (Exception)
        {
            // Another error is on its way already.
        }
    }
}
