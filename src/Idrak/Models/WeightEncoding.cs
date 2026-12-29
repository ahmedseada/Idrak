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

    // Whether a tensor a rule names is saved in `type`: also a stack of matrices, its rows whole blocks, and a table, which is
    // read by rows of values, with blocks that run across its rows. A type that needs scales beside it takes matrices alone.
    public static bool StoresNamed(ElementType type, ReadOnlySpan<int> shape, bool scaled, bool table)
    {
        if (Stores(type, shape) || scaled || shape.Length is not (2 or 3) || shape.Contains(0))
        {
            return Stores(type, shape);
        }

        return WholeRows(type, shape[^1]) || table && shape.Length == 2 && UnitRows(type, shape[1]) is var unit && shape[0] % unit == 0;
    }

    // The fewest rows of `columns` values that are whole blocks on whole bytes.
    public static int UnitRows(ElementType type, int columns)
    {
        int unit = 1;
        while (!WholeRows(type, checked(unit * columns)))
        {
            unit++;                                                       // at most the values of a block on whole bytes
        }

        return unit;
    }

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
            throw new NotSupportedException($"Weights are read in the element type {type.Name}, not saved: {BlockWriters.Refusal(type)}");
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
                    ((float*)target)[r] = scale > 0 ? scale : 1f;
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

    // The rows of a piece: where that is more than a packed format's group, a whole number of them, so a merge or an expansion
    // is asked for parts of the same sizes from one piece to the next and finds the memory of the last.
    private static int PieceRows(int columns, int rows, int unit = 1)
    {
        int piece = ComputeResources.WeightPieceRows((long)columns * sizeof(float), rows);
        piece = piece >= rows || piece <= Int4Weight.GroupSize ? piece : piece - piece % Int4Weight.GroupSize;
        return unit == 1 || piece >= rows ? piece : Math.Max(unit, piece - piece % unit);
    }

    // Every row of a tensor a piece at a time, in place where its values lie in host memory, else through one pooled buffer.
    // `unit`: a piece is whole multiples of so many rows.
    private static void ReadPieces(SavedTensor tensor, Piece take, int unit = 1)
    {
        int rows = tensor.Rows, columns = tensor.Columns;
        if (rows == 0 || columns == 0)
        {
            return;
        }

        int piece = PieceRows(columns, rows, unit);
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

    // The format whose codec writes the type: the codecs write the formats' own bytes, a method chosen for the type its own.
    private static WeightFormat? CodecOf(ElementType type) => BlockWriters.For(type) is null ? PlainFormat(type) : null;

    // A tensor's values as `type` to the file, a piece of rows at a time. rowScales: a scale per row the values are divided by,
    // or null; with `fill` they are computed here, as each piece is read, and are complete when this returns.
    public static void Write(PieceWriter file, SavedTensor tensor, ElementType type, float[]? rowScales = null, bool fill = false)
    {
        int columns = tensor.Columns;
        if (tensor is SavedTensor.TurnedMatrix turned && rowScales is null && file.CanSeek && type.BlockSize == 1 && type.BlockBits % 8 == 0
            && ComputeResources.WeightPieceRows((long)turned.Source.Columns * sizeof(float), turned.Source.Rows) < turned.Source.Rows)
        {
            WriteTurned(file, turned.Source, type);
            return;
        }

        bool same = CodecOf(type) == WeightFormat.Float32 && BitConverter.IsLittleEndian;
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
                file.Return(bytes);
                throw;
            }

            file.Write(bytes, length);
        }, tensor.Rows > 1 ? UnitRows(type, Math.Max(1, columns)) : 1);
    }

    // The transpose of a matrix as `type` (whole bytes a value) to the file, a piece of the matrix's rows at a time: each is a
    // block of the file's columns, written over the file's rows. So every value is read once, and only a piece is held.
    private static void WriteTurned(PieceWriter file, SavedTensor matrix, ElementType type)
    {
        int rows = matrix.Rows, columns = matrix.Columns, width = type.BlockBits / 8;
        int piece = PieceRows(columns, rows);
        bool same = CodecOf(type) == WeightFormat.Float32 && BitConverter.IsLittleEndian;
        long start = file.Position, rowBytes = (long)rows * width;
        float[]? block = null;
        try
        {
            for (int first = 0; first < rows && columns > 0; first += piece)
            {
                int count = Math.Min(piece, rows - first), size = checked(count * columns), length = checked(size * width);
                byte[] bytes = file.Rent(length);
                try
                {
                    if (same)
                    {
                        matrix.ReadTurned(first, count, MemoryMarshal.Cast<byte, float>(bytes.AsSpan(0, length)), count);   // the values are the stored bytes
                    }
                    else
                    {
                        block ??= ArrayPool<float>.Shared.Rent(size);            // the first piece is the longest
                        matrix.ReadTurned(first, count, block.AsSpan(0, size), count);
                        Encode(block.AsSpan(0, size), type, bytes.AsSpan(0, length), count, null, 0);
                    }
                }
                catch
                {
                    file.Return(bytes);
                    throw;
                }

                file.WriteRows(bytes, columns, count * width, start + (long)first * width, rowBytes);
            }
        }
        finally
        {
            if (block is not null)
            {
                ArrayPool<float>.Shared.Return(block);
            }
        }

        file.MoveTo(start + rowBytes * columns);
    }

    // A tensor's stored bytes to the file as they are, a piece of rows at a time.
    public static void Copy(PieceWriter file, SavedTensor tensor)
    {
        int rows = tensor.Rows, columns = tensor.Columns, unit = rows > 1 && columns > 0 ? UnitRows(tensor.StoredType!, columns) : 1;
        long unitBytes = tensor.StoredType!.ByteCount((long)unit * columns), rowBytes = Math.Max(columns == 0 ? 0 : 1, unitBytes / unit);
        int piece = ComputeResources.WeightPieceRows(rowBytes, rows);
        piece = piece >= rows ? piece : Math.Max(unit, piece - piece % unit);
        for (int first = 0; first < rows && rowBytes > 0; first += piece)
        {
            int n = Math.Min(piece, rows - first), length = checked((int)tensor.StoredType!.ByteCount((long)n * columns));
            byte[] bytes = file.Rent(length);
            try
            {
                tensor.ReadStoredRows(first, n, bytes.AsSpan(0, length));
            }
            catch
            {
                file.Return(bytes);
                throw;
            }

            file.Write(bytes, length);
        }
    }

    // Values (whole units) as `type`, on every thread; with rowScales, those of rows firstRow.. of `columns`, value / scale.
    private static unsafe void Encode(ReadOnlySpan<float> values, ElementType type, Span<byte> bytes, int columns, float[]? rowScales, int firstRow)
    {
        var codec = CodecOf(type) is { } format ? WeightCodec.For(format) : null;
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

    private readonly Stack<byte[]> _free = new(2);                          // this file's own: the shared pool keeps one per thread that returns it, unseen by the next to rent
    private Task? _writing;

    // A buffer to fill and give to Write (which takes it back), or to Return.
    public byte[] Rent(int length)
    {
        lock (_free)
        {
            while (_free.TryPop(out var buffer))
            {
                if (buffer.Length >= length)
                {
                    return buffer;
                }

                ArrayPool<byte>.Shared.Return(buffer);
            }
        }

        return ArrayPool<byte>.Shared.Rent(Math.Max(1, length));
    }

    public void Return(byte[] buffer)
    {
        lock (_free)
        {
            if (_free.Count < 2)
            {
                _free.Push(buffer);
                return;
            }
        }

        ArrayPool<byte>.Shared.Return(buffer);
    }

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

    // Whether MoveTo and WriteRows can be used.
    public bool CanSeek => stream.CanSeek;

    // Where the next piece goes, of a stream that seeks.
    public long Position
    {
        get
        {
            Finish();
            return stream.Position;
        }
    }

    // Writes `rows` rows of `length` bytes, one after another in a rented buffer (which it takes), `stride` bytes apart in the
    // file from `position` on. The next piece needs MoveTo.
    public void WriteRows(byte[] buffer, int rows, int length, long position, long stride)
    {
        try
        {
            Finish();
        }
        catch
        {
            Return(buffer);
            throw;
        }

        _writing = Task.Run(() =>
        {
            try
            {
                // A file straight at each row's place: a third less time than through the stream's position and buffer.
                var file = stream.GetType() == typeof(FileStream) ? ((FileStream)stream).SafeFileHandle : null;
                for (int row = 0; row < rows; row++)
                {
                    long at = position + row * stride;
                    if (file is not null)
                    {
                        RandomAccess.Write(file, buffer.AsSpan(row * length, length), at);
                        continue;
                    }

                    stream.Position = at;
                    stream.Write(buffer, row * length, length);
                }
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

        while (_free.TryPop(out var buffer))
        {
            ArrayPool<byte>.Shared.Return(buffer);
        }
    }
}
