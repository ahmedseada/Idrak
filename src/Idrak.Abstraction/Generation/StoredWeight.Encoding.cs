// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Numerics;
using System.Runtime.InteropServices;
using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Diagnostics;

namespace Idrak.Abstraction.Generation;

// Weights encoded from float values in any registered type, rows of a tied or frozen embedding table read from the same
// stored bytes, and rows whose length is not whole blocks of the type.
public sealed partial class StoredWeight
{
    /// <summary>What a refusal calls this use of a type.</summary>
    internal const string Use = "weights";

    /// <summary>
    /// The values each stored row holds: <see cref="Rows"/>, or more when those are not whole blocks of the type on whole
    /// bytes (an encoded weight's rows are then filled up with zeros, which the products give no effect).
    /// </summary>
    public int RowLength { get; }

    /// <summary>
    /// The weight [<paramref name="rows"/>, <paramref name="columns"/>] (inputs, outputs) of float values, row-major, stored as
    /// <paramref name="type"/> (a plain integer type with a scale per block: <see cref="ScaledTypes"/>) on
    /// <paramref name="device"/>. The values are encoded on the host, spread over the threads, straight into the stored rows:
    /// nothing else of the matrix's size is held.
    /// </summary>
    /// <exception cref="ArgumentException">The values do not fill the shape.</exception>
    /// <exception cref="NotSupportedException">The type cannot be read or written: the message names it and the missing part.</exception>
    public static unsafe StoredWeight Encode(ElementType type, ReadOnlySpan<float> values, int rows, int columns, Device device)
    {
        ArgumentNullException.ThrowIfNull(device);
        if (values.Length != (long)rows * columns)
        {
            throw new ArgumentException($"{values.Length} values do not fill [{rows}, {columns}].", nameof(values));
        }

        if (device.Backend.Kind == DeferredTensors.Kind)
        {
            // Encoded when the weight is placed, from a copy of the values (the span is not there then).
            float[] kept = values.ToArray();
            return FromRows(type, rows, columns, device, (first, count, destination) =>
            {
                kept.AsSpan(first * columns, count * columns).CopyTo(destination);
                return true;
            })!;
        }

        fixed (float* source = values)
        {
            float* pinned = source;
            return Written(type, rows, columns, device, (stored, target) =>
            {
                EncodeInputs(stored, pinned, 0, rows, rows, columns, target);
                return true;
            })!;
        }
    }

    /// <summary>
    /// <see cref="Encode"/> of a matrix [<paramref name="rows"/>, <paramref name="columns"/>] that <paramref name="read"/> gives a
    /// block of rows at a time (a checkpoint's tensor), so the matrix is never held as float32: the weight
    /// [rows, columns], or its transpose [columns, rows] when <paramref name="transposed"/> (an embedding table
    /// [vocabulary, dim] as a tied head's weight, whose stored rows are the table's). Null when
    /// <paramref name="read"/> cannot read the first block. On the deferred device (<see cref="DeferredTensors"/>) nothing is
    /// read now: <paramref name="read"/> is kept, and called when the weight moves to a device (it must then read every block).
    /// </summary>
    /// <param name="type">The type.</param>
    /// <param name="rows">The rows of the matrix read.</param>
    /// <param name="columns">Its columns.</param>
    /// <param name="device">Where the weight is made.</param>
    /// <param name="read">
    /// Reads rows [first, first + count) row-major into the span it gets (its arguments: first, count, destination) and
    /// returns true; false when it cannot, which only the first block may answer.
    /// </param>
    /// <param name="transposed">Make the weight of the transpose, [columns, rows].</param>
    /// <exception cref="InvalidDataException">A block after the first could not be read.</exception>
    /// <exception cref="NotSupportedException">The type cannot be read or written: the message names it and the missing part.</exception>
    public static unsafe StoredWeight? FromRows(ElementType type, int rows, int columns, Device device, Func<int, int, Span<float>, bool> read, bool transposed = false)
    {
        ArgumentNullException.ThrowIfNull(read);
        return Written(type, transposed ? columns : rows, transposed ? rows : columns, device, (stored, target) =>
        {
            // A piece of the weight at a time (ComputeResources.WeightPieceBytes), whole blocks of the type along the inputs.
            int unit = transposed ? 1 : stored.RowValues(1);
            int block = Math.Max(1, ComputeResources.WeightPieceRows((long)Math.Max(1, columns) * sizeof(float), rows) / unit) * unit;
            block = Math.Min(block, Math.Max(1, rows));
            float[] buffer = ArrayPool<float>.Shared.Rent(checked(block * columns));
            try
            {
                for (int first = 0; first < rows; first += block)
                {
                    int count = Math.Min(block, rows - first);
                    if (!read(first, count, buffer.AsSpan(0, count * columns)))
                    {
                        return first == 0 ? false : throw new InvalidDataException($"Rows [{first}, {first + count}) of [{rows}, {columns}] could not be read after the rows before them.");
                    }

                    fixed (float* source = buffer)
                    {
                        if (transposed)
                        {
                            EncodeOutputs(stored, source, first, count, columns, target);
                        }
                        else
                        {
                            EncodeInputs(stored, source, first, count, rows, columns, target);
                        }
                    }
                }

                return true;
            }
            finally
            {
                ArrayPool<float>.Shared.Return(buffer);
            }
        });
    }

    // The weight whose stored bytes `write` writes (given the type rows are stored in, and where they go): into the
    // device's memory where the host holds it, else a host copy of the stored bytes, uploaded once. Null when it writes none.
    private static unsafe StoredWeight? Written(ElementType type, int rows, int columns, Device device, Func<ElementType, nint, bool> write)
    {
        ArgumentNullException.ThrowIfNull(device);
        ArgumentOutOfRangeException.ThrowIfNegative(rows);
        ArgumentOutOfRangeException.ThrowIfNegative(columns);
        type = TypeUses.For(type, Use);
        TypeUses.Check(type, device, Use, written: false, Operations.Ops.StoredMatMul);
        int length = type.RowValues(rows);
        int bytes = checked((int)type.ByteCount((long)length * columns));
        Tensor? values = null;
        try
        {
            values = Tensor.Empty([columns, length], device, type, track: false);
            if (DeferredTensors.IsDeferred(values))
            {
                // Encoded when it moves to a device, straight into the memory it gets there.
                string name = $"[{rows}, {columns}] weights in {type.Name}";
                DeferredTensors.SetSource(values, name, words =>
                {
                    var stored = MemoryMarshal.AsBytes(words);
                    stored[bytes..].Clear();
                    fixed (byte* target = stored)
                    {
                        if (!write(type, (nint)target))
                        {
                            throw new InvalidDataException($"The values of the {name} could not be read.");
                        }
                    }
                });
                return new StoredWeight(values, null, null, default, rows, columns, length);
            }

            var host = values.Storage as IHostStorage;
            byte[]? staged = host is null ? GC.AllocateUninitializedArray<byte>(bytes) : null;
            var memory = host is null ? staged.AsSpan() : MemoryMarshal.AsBytes(host.HostMemory);
            memory[bytes..].Clear();                                        // what the last word has left
            bool written;
            fixed (byte* target = memory)
            {
                written = write(type, (nint)target);
            }

            if (!written)
            {
                values.Dispose();
                return null;
            }

            if (staged is not null)
            {
                values.Dispose();
                values = TensorScope.Untrack(Tensor.FromBytes(staged, type, [columns, length], device));
            }

            return new StoredWeight(values, null, null, default, rows, columns, length);
        }
        catch
        {
            values?.Dispose();
            throw;
        }
    }

    // Inputs [first, first + count) of every output, given as rows [count, outputs]: each output's values gathered a tile of
    // outputs at a time and encoded as whole blocks of its stored row.
    private static unsafe void EncodeInputs(ElementType type, float* source, int first, int count, int inputs, int outputs, nint target)
    {
        long rowBytes = type.ByteCount(type.RowValues(inputs)), at = type.ByteCount(first);
        int filled = type.RowValues(count), blockBytes = (int)type.ByteCount(filled), tile = Math.Max(4, 2 * Vector<float>.Count);
        HostParallel.For(outputs, Grain(filled), (from, to) =>
        {
            float[] columns = ArrayPool<float>.Shared.Rent(tile * filled);
            try
            {
                for (int j0 = from; j0 < to; j0 += tile)
                {
                    int width = Math.Min(tile, to - j0);
                    for (int p = 0; p < count; p++)
                    {
                        float* row = source + (long)p * outputs + j0;
                        for (int j = 0; j < width; j++)
                        {
                            columns[j * filled + p] = row[j];
                        }
                    }

                    for (int j = 0; j < width; j++)
                    {
                        var values = columns.AsSpan(j * filled, filled);
                        values[count..].Clear();
                        type.Encode(values, new Span<byte>((byte*)target + (j0 + j) * rowBytes + at, blockBytes));
                    }
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(columns);
            }
        });
    }

    // Outputs [first, first + count), given as rows [count, inputs]: each is a stored row.
    private static unsafe void EncodeOutputs(ElementType type, float* source, int first, int count, int inputs, nint target)
    {
        int filled = type.RowValues(inputs), rowBytes = (int)type.ByteCount(filled);
        HostParallel.For(count, Grain(filled), (from, to) =>
        {
            float[]? padded = filled == inputs ? null : ArrayPool<float>.Shared.Rent(filled);
            int together = padded is null ? Math.Max(1, (1 << 16) / inputs) : 1;   // whole rows, stored one after another
            for (int r = from; r < to; r += together)
            {
                int rows = Math.Min(together, to - r);
                var row = new ReadOnlySpan<float>(source + (long)r * inputs, rows * inputs);
                if (padded is not null)
                {
                    row.CopyTo(padded);
                    padded.AsSpan(inputs, filled - inputs).Clear();
                    row = padded.AsSpan(0, filled);
                }

                type.Encode(row, new Span<byte>((byte*)target + (long)(first + r) * rowBytes, rows * rowBytes));
            }

            if (padded is not null)
            {
                ArrayPool<float>.Shared.Return(padded);
            }
        });
    }

    private static int Grain(int values) => Math.Max(1, Devices.Cpu.CpuTuning.ParallelElements / Math.Max(1, values));

    /// <summary>
    /// The outputs <paramref name="indices"/> names, each its stored row widened to float32: [..., <see cref="Rows"/>]. What
    /// an embedding whose table [vocabulary, dim] is stored as this weight's rows reads (<see cref="Backend.StoredGather"/>);
    /// only the rows asked for are read. Fixed: no gradient.
    /// </summary>
    public Tensor Lookup(Tensor indices)
    {
        ArgumentNullException.ThrowIfNull(indices);
        indices.ThrowIfDisposed();
        if (indices.Device != Device)
        {
            throw new ArgumentException($"The table is on {Device}, the ids on {indices.Device}.", nameof(indices));
        }

        long start = Telemetry.Start(TelemetryLevel.Operations);
        var y = Tensor.Empty([.. indices.Shape, Rows], Device);
        if (RowLength == Rows)
        {
            Device.Backend.StoredGather(_values.Storage, _scales?.Storage, _zeros?.Storage, indices.Storage, y.Storage, indices.Size, Rows, Columns, Layout);
        }
        else
        {
            using var whole = Tensor.Empty([indices.Size, RowLength], Device, track: false);
            Device.Backend.StoredGather(_values.Storage, _scales?.Storage, _zeros?.Storage, indices.Storage, whole.Storage, indices.Size, RowLength, Columns, Layout);
            Device.Backend.Copy2D(whole.Storage, 0, RowLength, y.Storage, 0, Rows, indices.Size, Rows, accumulate: false);
        }

        return Tensor.Traced("embedding_stored", y, start);
    }

    /// <summary>A copy of the weight on its device: the same stored bytes and scales, no value read.</summary>
    public StoredWeight Copy()
    {
        Tensor? values = null, scales = null, zeros = null;
        try
        {
            values = Copied(_values);
            scales = _scales is null ? null : Copied(_scales);
            zeros = _zeros is null ? null : Copied(_zeros);
            return new StoredWeight(values, scales, zeros, Layout, Rows, Columns, RowLength);
        }
        catch
        {
            values?.Dispose();
            scales?.Dispose();
            zeros?.Dispose();
            throw;
        }

        // Through the host: made once, when a head sharing its weights with an embedding changes format.
        static Tensor Copied(Tensor source) => TensorScope.Untrack(Tensor.FromBytes(source.ToBytes(), source.ElementType, source.Shape, source.Device));
    }

    /// <summary>
    /// <paramref name="x"/> [m, <see cref="Rows"/>] with each row filled up with zeros to <see cref="RowLength"/>, what a product
    /// over the stored rows reads; null when the rows are whole blocks already (read <paramref name="x"/> itself).
    /// </summary>
    public Tensor? Filled(Tensor x)
    {
        ArgumentNullException.ThrowIfNull(x);
        if (RowLength == Rows)
        {
            return null;
        }

        int m = x.Size / Rows;
        var filled = Tensor.Empty([m, RowLength], Device, zeroed: true, track: false);
        Device.Backend.Copy2D(x.Storage, 0, Rows, filled.Storage, 0, RowLength, m, Rows, accumulate: false);
        return filled;
    }
}
