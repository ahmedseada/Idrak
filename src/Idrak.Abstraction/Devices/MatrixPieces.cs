// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.IO;

namespace Idrak.Abstraction.Devices;

/// <summary>
/// Reads part of a matrix [rows, columns] into <paramref name="destination"/>: its rows [<paramref name="first"/>,
/// <paramref name="first"/> + <paramref name="count"/>), row-major, or with <paramref name="columns"/> its columns of that
/// range, each one's rows after another ([<paramref name="count"/>, rows]: the rows of its transpose). Returns false, having
/// written nothing, when the source does not give its values in that order; a source that gives the first piece gives them all.
/// </summary>
/// <param name="columns">Whether the piece is columns.</param>
/// <param name="first">The first row or column.</param>
/// <param name="count">How many.</param>
/// <param name="destination">Exactly their values.</param>
public delegate bool MatrixPieceReader(bool columns, int first, int count, Span<float> destination);

/// <summary>
/// Reads the part [<paramref name="first"/>, <paramref name="first"/> + <paramref name="count"/>) of one dimension of a tensor
/// into <paramref name="destination"/> (<see cref="MatrixPieces.FillAlong"/>); false, having written nothing, when it cannot.
/// </summary>
/// <param name="first">Where the part begins.</param>
/// <param name="count">Its length.</param>
/// <param name="destination">Exactly its values.</param>
public delegate bool PartReader(int first, int count, Span<float> destination);

/// <summary>
/// Moves a matrix between a source and a device a piece at a time (<see cref="ComputeResources.WeightPieceBytes"/>), so a
/// large one is never held a second time in host memory: a tensor filled from a file, a layer's outputs read from its
/// weight. Every device runs the same steps, with its own copy into part of a storage (<see cref="Backend.UploadRange"/>)
/// and its own transposition.
/// </summary>
public static class MatrixPieces
{
    /// <summary>
    /// Fills <paramref name="tensor"/>, taken as a matrix of <paramref name="rows"/> rows, with what <paramref name="read"/>
    /// gives: by its rows, else by its columns (a weight stored transposed), turned on the device a piece at a time. A tensor
    /// in host memory is written in place. False, with nothing written, when the source gives neither.
    /// </summary>
    /// <param name="tensor">The tensor, of float32 values.</param>
    /// <param name="rows">Its rows; the columns are the rest of its shape.</param>
    /// <param name="read">The source.</param>
    /// <exception cref="InvalidDataException">A piece after the first could not be read.</exception>
    public static bool Fill(Tensor tensor, int rows, MatrixPieceReader read)
    {
        ArgumentNullException.ThrowIfNull(tensor);
        ArgumentNullException.ThrowIfNull(read);
        return Fill(tensor.Storage, tensor.Size, rows, read);
    }

    // The same of a storage's first `size` values.
    internal static bool Fill(Storage storage, int size, int rows, MatrixPieceReader read)
    {
        if (size == 0)
        {
            return true;
        }

        if (rows <= 0 || size % rows != 0)
        {
            throw new ArgumentOutOfRangeException(nameof(rows), rows, $"A tensor of {size} values has no such rows.");
        }

        var backend = storage.Backend;
        int columns = size / rows;
        bool filled = storage is IHostStorage host && !storage.Evicted ? Fill(host.HostMemory[..size], rows, read)
            : ByRows(backend, storage, rows, columns, read) || ByColumns(backend, storage, rows, columns, read);
        if (filled)
        {
            storage.Written();
        }

        return filled;
    }

    /// <summary>
    /// Fills <paramref name="tensor"/>, taken as [<paramref name="before"/>, <paramref name="along"/>, the rest], with what
    /// <paramref name="read"/> gives a piece of its middle dimension at a time ([before, count, the rest]), each copied between
    /// the others on the device: a tensor whose file keeps that dimension outermost, read forwards once. The source is asked
    /// for a part of no length first, so one that cannot give this dimension costs no memory. False, with nothing written,
    /// when it or the first piece could not be read.
    /// </summary>
    /// <param name="tensor">The tensor, of float32 values.</param>
    /// <param name="before">The product of the dimensions before the one it is read along.</param>
    /// <param name="along">That dimension.</param>
    /// <param name="read">Reads the part from its first argument on, of its second's length.</param>
    /// <exception cref="InvalidDataException">A piece after the first could not be read.</exception>
    public static bool FillAlong(Tensor tensor, int before, int along, PartReader read)
    {
        ArgumentNullException.ThrowIfNull(tensor);
        ArgumentNullException.ThrowIfNull(read);
        if (tensor.Size == 0)
        {
            return true;
        }

        if (before <= 0 || along <= 0 || tensor.Size % ((long)before * along) != 0)
        {
            throw new ArgumentOutOfRangeException(nameof(along), along, $"A tensor of {tensor.Size} values is not [{before}, {along}, …].");
        }

        if (!read(0, 0, default))
        {
            return false;                                                       // refused before a buffer of a slice is made for it
        }

        var backend = tensor.Backend;
        int after = tensor.Size / before / along, slice = checked(before * after);
        int piece = Math.Min(along, UploadRows(backend, (long)slice * sizeof(float), along));
        float[] buffer = ArrayPool<float>.Shared.Rent(checked(piece * slice));
        Storage? part = null;
        try
        {
            for (int first = 0; first < along; first += piece)
            {
                int count = Math.Min(piece, along - first);
                var values = buffer.AsSpan(0, count * slice);
                if (!read(first, count, values))
                {
                    return first == 0 ? false : throw new InvalidDataException($"The part [{first}, {first + count}) of {along} could not be read after those before it.");
                }

                if (before == 1)
                {
                    backend.UploadRange(values, tensor.Storage, checked(first * after));
                    continue;
                }

                part ??= backend.Allocate(checked(piece * slice), zeroed: false);
                backend.UploadRange(values, part, 0);
                backend.Copy2D(part, 0, count * after, tensor.Storage, checked(first * after), checked(along * after), before, count * after, accumulate: false);
            }
        }
        finally
        {
            part?.Release();
            ArrayPool<float>.Shared.Return(buffer);
        }

        tensor.Storage.Written();
        return true;
    }

    /// <summary><see cref="Fill(Tensor, int, MatrixPieceReader)"/> of host memory: rows straight into place, columns through one buffer of a piece.</summary>
    /// <param name="destination">The matrix, row-major.</param>
    /// <param name="rows">Its rows.</param>
    /// <param name="read">The source.</param>
    /// <exception cref="InvalidDataException">A piece after the first could not be read.</exception>
    public static bool Fill(Span<float> destination, int rows, MatrixPieceReader read)
    {
        ArgumentNullException.ThrowIfNull(read);
        if (destination.IsEmpty || read(false, 0, rows, destination))
        {
            return true;
        }

        int columns = destination.Length / rows, piece = ComputeResources.WeightPieceRows((long)rows * sizeof(float), columns);
        float[] buffer = ArrayPool<float>.Shared.Rent(checked(Math.Min(piece, columns) * rows));
        try
        {
            for (int first = 0; first < columns; first += piece)
            {
                int count = Math.Min(piece, columns - first);
                var values = buffer.AsSpan(0, count * rows);
                if (!Read(read, columns: true, first, count, columns, values))
                {
                    return false;
                }

                Transpose(values, rows, destination[first..], columns, count, rows);
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(buffer);
        }

        return true;
    }

    /// <summary>
    /// Columns [<paramref name="first"/>, <paramref name="first"/> + <paramref name="count"/>) of <paramref name="matrix"/>
    /// [rows, columns] on the host, each one's rows after another ([<paramref name="count"/>, rows]): gathered and turned on
    /// the device, so only they leave it.
    /// </summary>
    /// <param name="matrix">A matrix of float32 values.</param>
    /// <param name="first">The first column.</param>
    /// <param name="count">The columns.</param>
    /// <param name="destination">Exactly their values.</param>
    public static void ReadColumns(Tensor matrix, int first, int count, Span<float> destination)
    {
        ArgumentNullException.ThrowIfNull(matrix);
        if (matrix.Rank != 2)
        {
            throw new ArgumentException($"{Tensor.FormatShape(matrix.Shape)} is no matrix.", nameof(matrix));
        }

        int rows = matrix.Shape[0], columns = matrix.Shape[1];
        CheckColumns(rows, columns, first, count, destination.Length);
        if (destination.IsEmpty)
        {
            return;
        }

        var storage = matrix.Storage;
        if (storage is IHostStorage host && !storage.Evicted)
        {
            Transpose(host.HostMemory.Slice(first, checked((rows - 1) * columns + count)), columns, destination, rows, rows, count);
            return;
        }

        // A tensor still to be read has no memory to gather from: its written values, or its source by columns.
        if (storage is DeferredStorage { Kept: { } kept })
        {
            Transpose(kept.AsSpan(first, checked((rows - 1) * columns + count)), columns, destination, rows, rows, count);
            return;
        }

        if (storage is DeferredStorage { Pieces: { } pieces } && pieces(true, first, count, destination))
        {
            return;
        }

        var backend = matrix.Backend;
        var part = backend.Allocate(destination.Length, zeroed: false);
        try
        {
            backend.Copy2D(storage, first, columns, part, 0, count, rows, count, accumulate: false);
            Download(backend, part, rows, count, destination);
        }
        finally
        {
            part.Release();
        }
    }

    /// <summary>
    /// Copies columns [<paramref name="first"/>, <paramref name="first"/> + <paramref name="count"/>) of
    /// <paramref name="matrix"/> as they lie ([rows, <paramref name="count"/>]) into a storage of the device it is on: what
    /// <see cref="WriteColumns"/> writes back. False, having written nothing, when it is on another device, no matrix, or still
    /// to be read.
    /// </summary>
    /// <param name="matrix">The matrix, of float32 values.</param>
    /// <param name="first">The first column.</param>
    /// <param name="count">The columns.</param>
    /// <param name="destination">At least rows · <paramref name="count"/> values.</param>
    public static bool GatherColumns(Tensor matrix, int first, int count, Storage destination)
    {
        ArgumentNullException.ThrowIfNull(matrix);
        ArgumentNullException.ThrowIfNull(destination);
        if (matrix.Rank != 2 || matrix.Storage is DeferredStorage || !ReferenceEquals(matrix.Backend, destination.Backend))
        {
            return false;
        }

        int rows = matrix.Shape[0], columns = matrix.Shape[1];
        CheckColumns(rows, columns, first, count, checked(rows * count));
        if (rows > 0 && count > 0)
        {
            matrix.Backend.Copy2D(matrix.Storage, first, columns, destination, 0, count, rows, count, accumulate: false);
            destination.Written();
        }

        return true;
    }

    /// <summary>
    /// Writes <paramref name="columns"/> [rows, count] over columns [<paramref name="first"/>, <paramref name="first"/> + count)
    /// of <paramref name="matrix"/> [rows, columns], in place on the device both are on: a layer's weight changed a piece of
    /// outputs at a time.
    /// </summary>
    /// <param name="matrix">The matrix, of float32 values.</param>
    /// <param name="first">The first column written.</param>
    /// <param name="columns">The new columns.</param>
    public static void WriteColumns(Tensor matrix, int first, Tensor columns)
    {
        ArgumentNullException.ThrowIfNull(matrix);
        ArgumentNullException.ThrowIfNull(columns);
        if (matrix.Rank != 2 || columns.Rank != 2 || columns.Shape[0] != matrix.Shape[0] || !ReferenceEquals(matrix.Backend, columns.Backend))
        {
            throw new ArgumentException($"{Tensor.FormatShape(columns.Shape)} are no columns of {Tensor.FormatShape(matrix.Shape)} on one device.", nameof(columns));
        }

        int rows = matrix.Shape[0], count = columns.Shape[1];
        CheckColumns(rows, matrix.Shape[1], first, count, columns.Size);
        if (columns.Size > 0)
        {
            matrix.Backend.Copy2D(columns.Storage, 0, count, matrix.Storage, first, matrix.Shape[1], rows, count, accumulate: false);
            matrix.Storage.Written();
        }
    }

    /// <summary>
    /// <paramref name="destination"/>[c · <paramref name="destinationStride"/> + r] = <paramref name="source"/>[r ·
    /// <paramref name="sourceStride"/> + c] for r &lt; <paramref name="rows"/> and c &lt; <paramref name="columns"/>: a part of
    /// a matrix turned into a part of another, in tiles that stay in cache, on every thread for a large one.
    /// </summary>
    public static unsafe void Transpose(ReadOnlySpan<float> source, int sourceStride, Span<float> destination, int destinationStride, int rows, int columns)
    {
        if (rows <= 0 || columns <= 0)
        {
            return;
        }

        if (source.Length < (long)(rows - 1) * sourceStride + columns || destination.Length < (long)(columns - 1) * destinationStride + rows)
        {
            throw new ArgumentException($"[{rows}, {columns}] by steps of {sourceStride} and {destinationStride} does not fit {source.Length} and {destination.Length} values.");
        }

        int tile = Cpu.CpuTuning.TransposeSide;
        bool byRows = rows >= columns;                                      // the threads share out the longer side, whole tiles each
        int length = byRows ? rows : columns, other = byRows ? columns : rows, tiles = (length + tile - 1) / tile;
        fixed (float* input = source)
        fixed (float* output = destination)
        {
            nint from = (nint)input, to = (nint)output;
            HostParallel.For(tiles, Math.Max(1, Cpu.CpuTuning.ParallelElements / checked(tile * Math.Min(other, 1 << 16))), (t0, t1) =>
            {
                int start = t0 * tile, end = Math.Min(length, t1 * tile);
                var (r0, r1, c0, c1) = byRows ? (start, end, 0, columns) : (0, rows, start, end);
                for (int r = r0; r < r1; r += tile)
                {
                    int rowEnd = Math.Min(r1, r + tile);
                    for (int c = c0; c < c1; c += tile)
                    {
                        int columnEnd = Math.Min(c1, c + tile);
                        for (int i = r; i < rowEnd; i++)
                        {
                            float* row = (float*)from + (long)i * sourceStride, column = (float*)to + i;
                            for (int j = c; j < columnEnd; j++)
                            {
                                column[(long)j * destinationStride] = row[j];
                            }
                        }
                    }
                }
            });
        }
    }

    // [rows, columns] on the device to the host transposed, [columns, rows]: turned there, then one copy straight into place.
    internal static void Download(Backend backend, Storage matrix, int rows, int columns, Span<float> destination)
    {
        if (matrix is IHostStorage host && !matrix.Evicted)
        {
            Transpose(host.HostMemory[..destination.Length], columns, destination, rows, rows, columns);
            return;
        }

        var turned = backend.Allocate(destination.Length, zeroed: false);
        try
        {
            backend.Permute(matrix, turned, [columns, rows], [1, columns], accumulate: false);
            backend.DownloadRange(turned, 0, destination);
        }
        finally
        {
            turned.Release();
        }
    }

    internal static void CheckColumns(int rows, int columns, int first, int count, long length)
    {
        if (first < 0 || count < 0 || first > columns - count || length != (long)rows * count)
        {
            throw new ArgumentOutOfRangeException(nameof(count), $"Columns [{first}, {first + (long)count}) of [{rows}, {columns}] in {length} values.");
        }
    }

    // The rows of a piece that goes up at once: those the device takes without waiting for the transfer, where that is less
    // than a piece, so the next one is read meanwhile.
    private static int UploadRows(Backend backend, long rowBytes, int rows)
    {
        int piece = ComputeResources.WeightPieceRows(rowBytes, rows);
        return backend.QueuedUploadBytes is { } most && most >= rowBytes ? (int)Math.Min(piece, most / rowBytes) : piece;
    }

    // The rows a piece at a time through one buffer, each straight to its place on the device.
    private static bool ByRows(Backend backend, Storage storage, int rows, int columns, MatrixPieceReader read)
    {
        int piece = UploadRows(backend, (long)columns * sizeof(float), rows);
        float[] buffer = ArrayPool<float>.Shared.Rent(checked(Math.Min(piece, rows) * columns));
        try
        {
            for (int first = 0; first < rows; first += piece)
            {
                int count = Math.Min(piece, rows - first);
                var values = buffer.AsSpan(0, count * columns);
                if (!Read(read, columns: false, first, count, rows, values))
                {
                    return false;
                }

                backend.UploadRange(values, storage, checked(first * columns));
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(buffer);
        }

        return true;
    }

    // The columns a piece at a time: each uploaded as it was read, turned on the device and copied between the others' columns.
    private static bool ByColumns(Backend backend, Storage storage, int rows, int columns, MatrixPieceReader read)
    {
        int piece = Math.Min(columns, UploadRows(backend, (long)rows * sizeof(float), columns)), length = checked(piece * rows);
        float[] buffer = ArrayPool<float>.Shared.Rent(length);
        Storage? uploaded = null, turned = null;
        try
        {
            for (int first = 0; first < columns; first += piece)
            {
                int count = Math.Min(piece, columns - first);
                var values = buffer.AsSpan(0, count * rows);
                if (!Read(read, columns: true, first, count, columns, values))
                {
                    return false;
                }

                uploaded ??= backend.Allocate(length, zeroed: false);
                backend.UploadRange(values, uploaded, 0);
                if (count == columns)
                {
                    backend.Permute(uploaded, storage, [rows, columns], [1, rows], accumulate: false);
                    break;
                }

                turned ??= backend.Allocate(length, zeroed: false);
                backend.Permute(uploaded, turned, [rows, count], [1, rows], accumulate: false);
                backend.Copy2D(turned, 0, count, storage, first, columns, rows, count, accumulate: false);
            }
        }
        finally
        {
            uploaded?.Release();
            turned?.Release();
            ArrayPool<float>.Shared.Return(buffer);
        }

        return true;
    }

    // One piece; false only for the first, when the source does not give its values in this order.
    private static bool Read(MatrixPieceReader read, bool columns, int first, int count, int of, Span<float> values) =>
        read(columns, first, count, values) || (first == 0 ? false
            : throw new InvalidDataException($"The {(columns ? "columns" : "rows")} [{first}, {first + count}) of {of} could not be read after those before them."));
}
