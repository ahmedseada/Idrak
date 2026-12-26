// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Runtime.InteropServices;
using Idrak.Abstraction.Devices;

namespace Idrak.Abstraction;

// Typed tensors: a tensor knows the type of its values (its storage's), and a tensor of any type holds its values as the
// type stores them (a checkpoint's weights as stored, never widened), read and written through the type alone.
public sealed partial class Tensor
{
    /// <summary>
    /// The type of the tensor's values (its storage's, <see cref="Storage.Type"/>): float32 (<see cref="Types.F32"/>),
    /// the compute type of activations, for every tensor an operation makes; a stored weight's own type for a tensor made
    /// by <see cref="Stored(IElementType, ReadOnlySpan{byte}, ReadOnlySpan{int}, Device?)"/>.
    /// </summary>
    public IElementType Type => _storage.Type;

    /// <summary>
    /// A tensor of <paramref name="shape"/> on <paramref name="device"/> holding <paramref name="stored"/>, values of
    /// <paramref name="type"/> as the type stores them (its <see cref="IElementType.ByteCount"/> bytes for the shape's
    /// values: a checkpoint's bytes as they are, never widened). No <see cref="TensorScope"/> captures it (a weight, like
    /// <see cref="Persistent"/>).
    /// </summary>
    /// <param name="type">The values' type.</param>
    /// <param name="stored">The stored bytes.</param>
    /// <param name="shape">The tensor's shape (its values, not its bytes).</param>
    /// <param name="device">Where it lives (the default device when null).</param>
    /// <exception cref="ArgumentException">The bytes are fewer than the shape's values take.</exception>
    public static Tensor Stored(IElementType type, ReadOnlySpan<byte> stored, ReadOnlySpan<int> shape, Device? device = null)
    {
        ArgumentNullException.ThrowIfNull(type);
        int count = ElementCount(shape);
        long bytes = type.ByteCount(count);
        if (stored.Length < bytes)
        {
            throw new ArgumentException($"{count} values of {type.Name} take {bytes} bytes; {stored.Length} are given.", nameof(stored));
        }

        var rows = new CopiedRows(stored, StoredRows.Of(type, shape).RowBytes);
        return StoredFrom(type, shape, device ?? Device.Default, ref rows);
    }

    /// <summary>
    /// A tensor of <paramref name="shape"/> on <paramref name="device"/> of values of <paramref name="type"/> as the type
    /// stores them, made in place a piece of its rows at a time: <paramref name="write"/> writes each piece's stored bytes
    /// (rows of the outermost dimension) straight into the device's memory where it is the host's (the CPU's), else into one
    /// buffer of a piece, each piece uploaded at its place. So a stored tensor of any size one storage holds (2³¹ - 1 words, past what
    /// one array of bytes or one span holds) is made with no copy of it whole: a checkpoint's bytes read, or a type's encoder
    /// writing, a piece at a time. Where each row of the shape is whole groups of the type's blocks, each piece is whole rows
    /// (at most a few MiB, its first byte on a word); else the tensor is one piece. No <see cref="TensorScope"/> captures it.
    /// </summary>
    /// <param name="type">The values' type.</param>
    /// <param name="shape">The tensor's shape (its values, not its bytes).</param>
    /// <param name="write">Writes rows [first, first + count) as the type stores them into the span given, exactly their bytes.</param>
    /// <param name="device">Where it lives (the default device when null).</param>
    /// <exception cref="ArgumentException">One piece would pass what one span holds (a row's bytes, or a tensor whose rows are not whole groups).</exception>
    public static Tensor Stored(IElementType type, ReadOnlySpan<int> shape, StoredRowsWriter write, Device? device = null)
    {
        ArgumentNullException.ThrowIfNull(type);
        ArgumentNullException.ThrowIfNull(write);
        var rows = new WrittenRows(write);
        return StoredFrom(type, shape, device ?? Device.Default, ref rows);
    }

    /// <summary>
    /// This stored tensor on <paramref name="device"/> uploaded from where its words lie, a file's mapping (the CPU's
    /// <see cref="Devices.Cpu.MappedStorage"/>), a piece at a time: one host copy (into the device's staging) where reading
    /// its rows first copies them out of the mapping and again into a buffer of the pieces. With
    /// <see cref="ComputeResources.MappedUploadReads"/>, its bytes are read from the file (read ahead, or now where every
    /// move reads: several reads at once, <see cref="Devices.MappedReads"/>) instead of faulted in from the mapping a page at
    /// a time; the mapping serves where they are not read. The same words, so the same tensor. Null for a tensor not read in place, a move to
    /// the CPU, or words the mapping does not hold whole (the caller moves it as any).
    /// </summary>
    internal Tensor? StoredOnto(Device device)
    {
        ThrowIfDisposed();
        var source = _storage;
        long bytes = (long)source.Length * sizeof(float);
        if (device.Type == DeviceType.Cpu || !source.Typed || source is not Devices.Cpu.MappedStorage mapped || mapped.Mapping.Length < bytes
            || bytes != Type.ByteCount(Size))
        {
            return null;
        }

        var storage = device.Backend.Allocate(Type, Size, zeroed: false);
        try
        {
            if (storage.Length != source.Length)
            {
                storage.Release();
                return null;
            }

            int piece = (int)(PieceBytes / sizeof(float));
            var reading = Devices.MappedReads.Reading(mapped.Mapping, device);
            if (reading != MappedUploadReading.Mapping && Devices.MappedReads.Take(mapped, now: reading == MappedUploadReading.Always) is { } staged)
            {
                bool uploaded = false;
                try
                {
                    var read = MemoryMarshal.Cast<byte, float>(staged.Bytes);
                    for (int at = 0; at < storage.Length; at += piece)
                    {
                        int count = Math.Min(piece, storage.Length - at);
                        device.Backend.UploadRange(read.Slice(at, count), storage, at);
                    }

                    uploaded = true;
                }
                finally
                {
                    if (uploaded)
                    {
                        Devices.MappedReads.Uploaded(mapped, staged);                // kept in the host tier, or given back
                    }
                    else
                    {
                        staged.Dispose();
                    }
                }

                device.Backend.StoredPlaced(storage, _shape);
                return new Tensor([.. _shape], storage, device, track: false);
            }

            for (int at = 0; at < storage.Length; at += piece)
            {
                int count = Math.Min(piece, storage.Length - at);
                if (!Devices.Cpu.CpuBackend.TryMappedWords(source, at, count, out var words))
                {
                    throw new InvalidOperationException($"Words [{at}, {at + count}) of a mapped {Type.Name} tensor are not in its mapping.");
                }

                device.Backend.UploadRange(words, storage, at);
            }

            device.Backend.StoredPlaced(storage, _shape);                    // a backend may build the type's kernels ahead
            return new Tensor([.. _shape], storage, device, track: false);
        }
        catch
        {
            storage.Release();
            throw;
        }
    }

    /// <summary>
    /// A tensor of <paramref name="shape"/> on <paramref name="device"/> over <paramref name="storage"/>, a storage of stored
    /// values its device made itself (over a file's mapping: <see cref="IMappedStorageBackend.MapStorage"/>), taken as it
    /// is: the tensor releases it. No <see cref="TensorScope"/> captures it.
    /// </summary>
    internal static Tensor OverStored(Storage storage, ReadOnlySpan<int> shape, Device device)
    {
        device.Backend.StoredPlaced(storage, shape);                        // a backend may build the type's kernels ahead
        return new Tensor(shape.ToArray(), storage, device, track: false);
    }

    /// <summary>
    /// Rows [<paramref name="first"/>, + <paramref name="count"/>) of the tensor's outermost dimension, as its type stores
    /// them, into <paramref name="destination"/> (their bytes; where its rows are not whole groups of the type's blocks, only
    /// all its rows at once): a stored tensor of any size read a piece at a time (<see cref="ToBytes"/> gives one array).
    /// </summary>
    /// <param name="first">The first row.</param>
    /// <param name="count">The rows.</param>
    /// <param name="destination">At least the rows' bytes.</param>
    /// <exception cref="ArgumentOutOfRangeException">The rows are not the tensor's, or not whole groups of its type's blocks, or the destination is shorter than their bytes.</exception>
    public void ReadStoredRows(int first, int count, Span<byte> destination)
    {
        ThrowIfDisposed();
        var rows = StoredRows.Of(Type, _shape);
        var (at, length) = rows.Bytes(first, count);
        if (destination.Length < length)
        {
            throw new ArgumentOutOfRangeException(nameof(destination), $"Rows [{first}, {first + count}) of {Type.Name} take {length} bytes; {destination.Length} are given.");
        }

        var storage = ReadStorage(out var scratch);
        try
        {
            long w0 = at / sizeof(float), w1 = (at + length + sizeof(float) - 1) / sizeof(float);
            int offset = (int)(at - w0 * sizeof(float));
            if (storage is IHostStorage host)
            {
                MemoryMarshal.AsBytes(host.HostMemory.Slice((int)w0, (int)(w1 - w0))).Slice(offset, (int)length).CopyTo(destination);
                return;
            }

            float[] words = ArrayPool<float>.Shared.Rent((int)Math.Max(1, w1 - w0));
            try
            {
                Backend.DownloadRange(storage, (int)w0, words.AsSpan(0, (int)(w1 - w0)));
                MemoryMarshal.AsBytes(words.AsSpan(0, (int)(w1 - w0))).Slice(offset, (int)length).CopyTo(destination);
            }
            finally
            {
                ArrayPool<float>.Shared.Return(words);
            }
        }
        finally
        {
            scratch?.Release();
        }
    }

    // The bytes of a stored tensor's pieces: at most this many bytes of its rows, and this many of their values (the
    // float32 values an encoder writes them from, read a piece at a time too). A load's float32 values made on a device go
    // in pieces of PieceValues as well (CheckpointWeights.ReadOnto). One default for both; a setting for them would be a
    // ComputeResources property read here.
    internal const long PieceBytes = 1L << 22, PieceValues = 1L << 20;

    // How a stored tensor of a type and shape is cut into pieces of rows (its outermost dimension): whole rows a piece where
    // each row is whole groups of the type's blocks (so every piece's bytes begin where a block does), a count of rows a
    // piece that keeps each piece's first byte on a word; else one piece, the whole tensor.
    private readonly record struct StoredRows(int Rows, bool Whole, long RowValues, long RowBytes, long Total, int Step)
    {
        public static StoredRows Of(IElementType type, ReadOnlySpan<int> shape)
        {
            int count = ElementCount(shape), rows = shape.Length > 0 ? shape[0] : 1;
            long total = type.ByteCount(count), rowValues = rows > 0 ? count / rows : 0, rowBytes = type.ByteCount(rowValues);
            if (count == 0 || rows <= 1 || type.ByteCount(2 * rowValues) != 2 * rowBytes)
            {
                return new StoredRows(rows, false, rowValues, rowBytes, total, Math.Max(1, rows));   // one piece: the whole tensor
            }

            long align = sizeof(float) / (long)System.Numerics.BigInteger.GreatestCommonDivisor(rowBytes, sizeof(float));
            long step = Math.Max(1, Math.Min(PieceBytes / rowBytes, PieceValues / rowValues)) / align * align;
            return new StoredRows(rows, true, rowValues, rowBytes, total, (int)Math.Min(rows, Math.Max(align, step)));
        }

        // The most bytes one piece takes.
        public long MostPiece => Whole ? Step * RowBytes : Total;

        // The byte range of rows [first, first + count): whole rows where the rows are pieces, else all of them at once.
        public (long At, long Length) Bytes(int first, int count)
        {
            if (!Whole)
            {
                return first == 0 && count == Rows ? (0, Total)
                    : throw new ArgumentOutOfRangeException(nameof(first), $"Its rows are not whole groups of its type's blocks: they are read all at once, not rows [{first}, {first + count}).");
            }

            if (first < 0 || count < 0 || (long)first + count > Rows)
            {
                throw new ArgumentOutOfRangeException(nameof(count), $"Rows [{first}, {first + count}) of a tensor of {Rows}.");
            }

            return (first * RowBytes, count * RowBytes);
        }
    }

    // A piece's rows written into the span given (exactly their bytes): a type parameter, so a span's rows (copied or
    // encoded) need no delegate.
    private interface IStoredRows
    {
        void Write(int first, int count, Span<byte> destination);
    }

    private readonly struct WrittenRows(StoredRowsWriter write) : IStoredRows
    {
        public void Write(int first, int count, Span<byte> destination) => write(first, count, destination);
    }

    private readonly ref struct CopiedRows(ReadOnlySpan<byte> stored, long rowBytes) : IStoredRows
    {
        private readonly ReadOnlySpan<byte> _stored = stored;

        public void Write(int first, int count, Span<byte> destination) => _stored.Slice((int)(first * rowBytes), destination.Length).CopyTo(destination);
    }

    // Rows written by the type's encoder from their float32 values (each group's bytes made from its own values alone, so
    // the same bytes a piece at a time as whole), into bytes cleared first.
    private readonly ref struct EncodedRows(IElementType type, ReadOnlySpan<float> values, long rowValues) : IStoredRows
    {
        private readonly ReadOnlySpan<float> _values = values;

        public void Write(int first, int count, Span<byte> destination)
        {
            destination.Clear();
            type.Write(_values.Slice((int)(first * rowValues), (int)(count * rowValues)), destination);
        }
    }

    // The tensor of a type and shape made in place, a piece of its rows at a time (StoredRows): each piece written into the
    // host memory of a storage there (the CPU's), else (a device's) into one pooled buffer of a piece and uploaded at its
    // place, so no buffer of the whole tensor is made or kept by the pool (a tensor of one piece: its words, uploaded once);
    // the bytes past the last value's, in the last word, cleared.
    private static Tensor StoredFrom<TR>(IElementType type, ReadOnlySpan<int> shape, Device device, scoped ref TR rows)
        where TR : IStoredRows, allows ref struct
    {
        var pieces = StoredRows.Of(type, shape);
        if (pieces.MostPiece > int.MaxValue - sizeof(float))
        {
            throw new ArgumentException(pieces.Whole
                ? $"A row of {pieces.RowValues} values of {type.Name} takes {pieces.RowBytes} bytes: past what one piece holds (2³¹ - 1 bytes)."
                : $"{ElementCount(shape)} values of {type.Name} in rows that are not whole groups of its blocks take {pieces.Total} bytes: past what one piece holds (2³¹ - 1 bytes).", nameof(shape));
        }

        int count = ElementCount(shape);
        var storage = device.Backend.Allocate(type, count, zeroed: false);
        try
        {
            if (storage is IHostStorage host)
            {
                Fill(host.HostMemory, pieces, ref rows);
            }
            else if (pieces.Whole && pieces.Rows > pieces.Step)
            {
                Upload(device.Backend, storage, pieces, ref rows);
            }
            else
            {
                float[] words = ArrayPool<float>.Shared.Rent(Math.Max(1, storage.Length));
                try
                {
                    Fill(words.AsSpan(0, storage.Length), pieces, ref rows);
                    device.Backend.Upload(words.AsSpan(0, storage.Length), storage);
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(words);
                }
            }

            device.Backend.StoredPlaced(storage, shape);                     // a backend may build the type's kernels ahead
            return new Tensor(shape.ToArray(), storage, device, track: false);
        }
        catch
        {
            storage.Release();
            throw;
        }

        static void Fill(Span<float> words, StoredRows pieces, scoped ref TR rows)
        {
            for (int first = 0; first < pieces.Rows; first += pieces.Step)
            {
                int count = Math.Min(pieces.Step, pieces.Rows - first);
                var (at, length) = pieces.Bytes(first, count);
                var into = MemoryMarshal.AsBytes(words.Slice((int)(at / sizeof(float)), (int)((length + sizeof(float) - 1) / sizeof(float))));
                rows.Write(first, count, into[..(int)length]);
            }

            int last = (int)(pieces.Total / sizeof(float));
            if (pieces.Total % sizeof(float) != 0)
            {
                MemoryMarshal.AsBytes(words.Slice(last, 1))[(int)(pieces.Total % sizeof(float))..].Clear();
                last++;
            }

            words[last..].Clear();
        }

        // A device's storage a piece at a time: each piece's words (every piece but the last begins and ends on a word, as
        // StoredRows cuts them) written into one pooled buffer and uploaded at their place; the last word's bytes past the
        // values, and the storage's words past them, cleared.
        static void Upload(Backend backend, Storage storage, StoredRows pieces, scoped ref TR rows)
        {
            int pieceWords = (int)((pieces.MostPiece + sizeof(float) - 1) / sizeof(float));
            float[] buffer = ArrayPool<float>.Shared.Rent(Math.Max(1, pieceWords));
            try
            {
                long written = 0;
                for (int first = 0; first < pieces.Rows; first += pieces.Step)
                {
                    int count = Math.Min(pieces.Step, pieces.Rows - first);
                    var (at, length) = pieces.Bytes(first, count);
                    int words = (int)((length + sizeof(float) - 1) / sizeof(float));
                    var bytes = MemoryMarshal.AsBytes(buffer.AsSpan(0, words));
                    rows.Write(first, count, bytes[..(int)length]);
                    bytes[(int)length..].Clear();
                    backend.UploadRange(buffer.AsSpan(0, words), storage, (int)(at / sizeof(float)));
                    written = at / sizeof(float) + words;
                }

                buffer.AsSpan(0, pieceWords).Clear();
                for (long at = written; at < storage.Length; at += pieceWords)
                {
                    backend.UploadRange(buffer.AsSpan(0, (int)Math.Min(pieceWords, storage.Length - at)), storage, (int)at);
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(buffer);
            }
        }
    }

    /// <summary>
    /// A tensor of <paramref name="shape"/> holding <paramref name="values"/> written as <paramref name="type"/> (by the
    /// type's writer, <see cref="IElementType.Write(ReadOnlySpan{float}, Span{byte})"/>): a weight stored as any type.
    /// </summary>
    /// <param name="type">The type the values are written as.</param>
    /// <param name="values">The values.</param>
    /// <param name="shape">The tensor's shape.</param>
    /// <param name="device">Where it lives (the default device when null).</param>
    /// <exception cref="ArgumentException">The values do not fill the shape.</exception>
    public static Tensor Stored(IElementType type, ReadOnlySpan<float> values, ReadOnlySpan<int> shape, Device? device = null)
    {
        ArgumentNullException.ThrowIfNull(type);
        if (values.Length != ElementCount(shape))
        {
            throw new ArgumentException($"{values.Length} values cannot fill a tensor of shape {FormatShape(shape)}.", nameof(values));
        }

        // Written a piece of rows at a time, straight into the device's memory where it is the host's: no array of the
        // tensor's bytes whole (which a tensor past 2 GiB would not fit).
        var rows = new EncodedRows(type, values, StoredRows.Of(type, shape).RowValues);
        return StoredFrom(type, shape, device ?? Device.Default, ref rows);
    }

    /// <summary>
    /// Replaces the tensor's values with <paramref name="stored"/>, its own type's bytes for every value (as
    /// <see cref="ToBytes"/> gives them), written where its storage holds them: a weights file's tensor read back as stored.
    /// </summary>
    /// <exception cref="ArgumentException">The bytes are fewer than the tensor's values take.</exception>
    internal void LoadStored(ReadOnlySpan<byte> stored)
    {
        ThrowIfDisposed();
        long bytes = Type.ByteCount(Size);
        if (stored.Length < bytes)
        {
            throw new ArgumentException($"{Size} values of {Type.Name} take {bytes} bytes; {stored.Length} are given.", nameof(stored));
        }

        var pieces = StoredRows.Of(Type, _shape);
        var rows = new CopiedRows(stored, pieces.RowBytes);
        if (_storage is IHostStorage host)
        {
            FillStored(host.HostMemory, pieces, ref rows);
            return;
        }

        float[] words = ArrayPool<float>.Shared.Rent(Math.Max(1, _storage.Length));
        try
        {
            FillStored(words.AsSpan(0, _storage.Length), pieces, ref rows);
            Backend.Upload(words.AsSpan(0, _storage.Length), _storage);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(words);
        }

        static void FillStored(Span<float> words, StoredRows pieces, scoped ref CopiedRows rows)
        {
            for (int first = 0; first < pieces.Rows; first += pieces.Step)
            {
                int count = Math.Min(pieces.Step, pieces.Rows - first);
                var (at, length) = pieces.Bytes(first, count);
                var into = MemoryMarshal.AsBytes(words.Slice((int)(at / sizeof(float)), (int)((length + sizeof(float) - 1) / sizeof(float))));
                rows.Write(first, count, into[..(int)length]);
            }
        }
    }

    /// <summary>
    /// The tensor's values as its type stores them (<see cref="IElementType.ByteCount"/> bytes for its values), in one array:
    /// a tensor whose bytes pass what one array holds is read a piece at a time (<see cref="ReadStoredRows"/>).
    /// </summary>
    /// <exception cref="InvalidOperationException">Its bytes pass what one array holds.</exception>
    public byte[] ToBytes()
    {
        ThrowIfDisposed();
        long bytes = Type.ByteCount(Size);
        if (bytes > Array.MaxLength)
        {
            throw new InvalidOperationException($"{Size} values of {Type.Name} take {bytes} bytes, past what one array holds: read them a piece of rows at a time (ReadStoredRows).");
        }

        var storage = ReadStorage(out var scratch);
        try
        {
            float[] words = ArrayPool<float>.Shared.Rent(Math.Max(1, storage.Length));
            try
            {
                Backend.Download(storage, words.AsSpan(0, storage.Length));
                return MemoryMarshal.AsBytes(words.AsSpan(0, (int)((bytes + sizeof(float) - 1) / sizeof(float))))[..(int)bytes].ToArray();
            }
            finally
            {
                ArrayPool<float>.Shared.Return(words);
            }
        }
        finally
        {
            scratch?.Release();
        }
    }

    /// <summary>
    /// The result of an operation that computes in float64 where an input's values need it (a float of more than
    /// float32's bits, an integer past 2²⁴, as a code, scale or minimum: the float64 lanes'): held as float64
    /// (<see cref="Types.F64"/>) where an input's values are so, so a float64 result is never rounded to float32; float32,
    /// the compute type of activations, otherwise. Read from the inputs' descriptions alone (never a type's name).
    /// </summary>
    internal static Tensor ResultFor(ReadOnlySpan<int> shape, Device device, Tensor a, Tensor? b = null)
    {
        if (!Wide(a) && (b is null || !Wide(b)))
        {
            return Empty(shape, device);
        }

        var storage = device.Backend.Allocate(Types.F64.Type, ElementCount(shape), zeroed: false);
        return new Tensor(shape.ToArray(), storage, device, track: true);

        static bool Wide(Tensor t) => t._storage.Typed && Devices.Cpu.CpuBackend.WideValues(t._storage.Type);
    }

    // A typed storage's values as float32, read through its type (ToArray of a tensor whose storage holds another type).
    private static void ReadTyped(Backend backend, Storage storage, Span<float> values)
    {
        float[] words = ArrayPool<float>.Shared.Rent(Math.Max(1, storage.Length));
        try
        {
            backend.Download(storage, words.AsSpan(0, storage.Length));
            storage.Type.Read(MemoryMarshal.AsBytes(words.AsSpan(0, storage.Length)), values);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(words);
        }
    }
}

/// <summary>
/// Writes rows [<paramref name="first"/>, <paramref name="first"/> + <paramref name="count"/>) of a stored tensor (its
/// outermost dimension) as its type stores them into <paramref name="destination"/>, which is exactly their bytes
/// (<see cref="Tensor.Stored(IElementType, ReadOnlySpan{int}, StoredRowsWriter, Device?)"/>).
/// </summary>
/// <param name="first">The first row.</param>
/// <param name="count">The rows.</param>
/// <param name="destination">Their bytes, to be written whole.</param>
public delegate void StoredRowsWriter(int first, int count, Span<byte> destination);
