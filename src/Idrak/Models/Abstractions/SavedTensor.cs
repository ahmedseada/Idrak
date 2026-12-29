// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Runtime.InteropServices;
using Idrak.Abstraction.Formats;
using Idrak.Abstraction.Generation;

namespace Idrak.Models.Abstractions;

/// <summary>
/// A tensor to write to a file, read a few rows at a time as it is written: the values of an array or of a tensor on any
/// device, a weight kept as stored (<see cref="StoredWeight"/>), a tensor of another checkpoint, or a source of one's own.
/// So a file of any size is written through a bounded piece of host memory (<see cref="ComputeResources.WeightPieceBytes"/>),
/// and where a weight is written in the type it is stored in its bytes are copied unchanged.
/// </summary>
/// <remarks>A tensor of three dimensions or more is read by its outermost; a vector is one row.</remarks>
public abstract class SavedTensor
{
    /// <summary>A tensor <paramref name="name"/> of <paramref name="shape"/>.</summary>
    protected SavedTensor(string name, IReadOnlyList<int> shape)
    {
        ArgumentNullException.ThrowIfNull(name);
        ArgumentNullException.ThrowIfNull(shape);
        Name = name;
        Shape = [.. shape];
        Rows = shape.Count < 2 ? 1 : shape[0];
        long columns = 1;
        for (int d = shape.Count < 2 ? 0 : 1; d < shape.Count; d++)
        {
            columns = checked(columns * shape[d]);
        }

        Columns = checked((int)columns);
    }

    /// <summary>The name it is written under.</summary>
    public string Name { get; }

    /// <summary>Its shape in the file, outermost first.</summary>
    public IReadOnlyList<int> Shape { get; }

    /// <summary>The rows it is read by: the outermost dimension, 1 for a vector or a single value.</summary>
    public int Rows { get; }

    /// <summary>The values of a row.</summary>
    public int Columns { get; }

    /// <summary>
    /// Writes the values of rows [<paramref name="first"/>, <paramref name="first"/> + <paramref name="count"/>) into
    /// <paramref name="destination"/> (exactly their values), row-major. Called from one thread at a time, in any order and
    /// more than once.
    /// </summary>
    public abstract void ReadRows(int first, int count, Span<float> destination);

    /// <summary>The values of those rows where they lie in host memory, or an empty span (the default) when they do not: read with <see cref="ReadRows"/> then.</summary>
    public virtual ReadOnlySpan<float> RowsInPlace(int first, int count) => default;

    /// <summary>
    /// The type the rows are stored in where they come from, whole rows of it one after another, when their bytes can be
    /// copied (<see cref="ReadStoredRows"/>): with <see cref="ReadScaling"/> they give the values <see cref="ReadRows"/>
    /// gives. Null (the default) otherwise.
    /// </summary>
    public virtual ElementType? StoredType => null;

    /// <summary>The scales the stored values take, or null (the default).</summary>
    public virtual StoredScaling? ReadScaling() => null;

    /// <summary>Copies the stored bytes of rows [<paramref name="first"/>, <paramref name="first"/> + <paramref name="count"/>) into <paramref name="destination"/> (exactly their bytes); only where <see cref="StoredType"/> is given.</summary>
    public virtual void ReadStoredRows(int first, int count, Span<byte> destination) =>
        throw new NotSupportedException($"'{Name}' has no stored bytes to copy ({nameof(StoredType)} is null).");

    /// <summary>Called when the tensor has been written: lets go of what it read whole. Does nothing by default.</summary>
    public virtual void Release()
    {
    }

    /// <summary>The values <paramref name="values"/> gives when they are first asked for, held until the tensor is written.</summary>
    /// <param name="name">The name in the file.</param>
    /// <param name="shape">The shape in the file.</param>
    /// <param name="values">Gives every value, row-major.</param>
    public static SavedTensor From(string name, IReadOnlyList<int> shape, Func<float[]> values)
    {
        ArgumentNullException.ThrowIfNull(values);
        return new Produced(name, shape, values);
    }

    /// <summary>
    /// The values of <paramref name="tensor"/>, read from its device a piece at a time, or its transpose when
    /// <paramref name="transposed"/> (a projection [inputs, outputs] saved [outputs, inputs]).
    /// </summary>
    public static SavedTensor From(string name, Tensor tensor, bool transposed = false)
    {
        ArgumentNullException.ThrowIfNull(tensor);
        if (transposed && tensor.Rank != 2)
        {
            throw new ArgumentException($"'{name}' is {Tensor.FormatShape(tensor.Shape)}: only a matrix is transposed.", nameof(tensor));
        }

        return ReferenceEquals(tensor.ElementType, ElementType.Float32) ? transposed ? new Transposed(name, tensor) : new Whole(name, tensor)
            : From(name, transposed ? [tensor.Shape[1], tensor.Shape[0]] : [.. tensor.Shape],
                () => transposed ? HostParallel.Transpose(tensor.ToArray(), tensor.Shape[0], tensor.Shape[1]) : tensor.ToArray());
    }

    /// <summary>A weight kept as stored, [outputs, inputs] in the file: its bytes copied where the file takes its type, else widened a piece at a time.</summary>
    public static SavedTensor From(string name, StoredWeight weight)
    {
        ArgumentNullException.ThrowIfNull(weight);
        return new Kept(name, weight);
    }

    /// <summary>
    /// The tensor <paramref name="stored"/> of another checkpoint, <paramref name="store"/>, as it stores it: read a few rows
    /// at a time where the store can, and its bytes copied where the file takes the type they are stored in.
    /// </summary>
    public static SavedTensor From(string name, ITensorStore store, string stored)
    {
        ArgumentNullException.ThrowIfNull(store);
        ArgumentNullException.ThrowIfNull(stored);
        return new OfStore(name, store, stored);
    }

    /// <summary>
    /// <paramref name="weight"/> ([outputs, inputs]) with <paramref name="adapter"/> folded in, a piece of outputs at a time
    /// (<see cref="ILinearAdapter.ForOutputs"/>; an adapter that has no such part is folded into the whole matrix, which is
    /// held while it is written). Neither the layer's weight nor its adapter changes.
    /// </summary>
    public static SavedTensor Merged(SavedTensor weight, ILinearLayer layer, ILinearAdapter adapter)
    {
        ArgumentNullException.ThrowIfNull(weight);
        ArgumentNullException.ThrowIfNull(layer);
        ArgumentNullException.ThrowIfNull(adapter);
        return new Adapted(weight, layer, adapter);
    }

    // The rows asked for, checked.
    private void Check(int first, int count, long length, long needed)
    {
        if (first < 0 || count < 0 || first > Rows - count || length != needed)
        {
            throw new ArgumentOutOfRangeException(nameof(count), $"Rows [{first}, {first + (long)count}) of '{Name}' {Tensor.FormatShape([.. Shape])} into {length}, which take {needed}.");
        }
    }

    private sealed class Produced(string name, IReadOnlyList<int> shape, Func<float[]> values) : SavedTensor(name, shape)
    {
        private float[]? _values;

        public override ReadOnlySpan<float> RowsInPlace(int first, int count)
        {
            if (_values is null)
            {
                _values = values();
                if (_values.Length != (long)Rows * Columns)
                {
                    int given = _values.Length;
                    _values = null;
                    throw new ArgumentException($"'{Name}': {given} values do not fill [{string.Join(", ", Shape)}].");
                }
            }

            return _values.AsSpan(checked(first * Columns), checked(count * Columns));
        }

        public override void ReadRows(int first, int count, Span<float> destination) => RowsInPlace(first, count).CopyTo(destination);

        public override void Release() => _values = null;
    }

    private sealed class Whole(string name, Tensor tensor) : SavedTensor(name, [.. tensor.Shape])
    {
        public override ReadOnlySpan<float> RowsInPlace(int first, int count) =>
            tensor.Storage is IHostStorage host && !tensor.Storage.Evicted ? host.HostMemory.Slice(checked(first * Columns), checked(count * Columns)) : default;

        public override void ReadRows(int first, int count, Span<float> destination)
        {
            Check(first, count, destination.Length, (long)count * Columns);
            tensor.CopyTo(destination, checked(first * Columns));
        }
    }

    // A matrix [inputs, outputs] read by its columns.
    private sealed class Transposed(string name, Tensor tensor) : SavedTensor(name, [tensor.Shape[1], tensor.Shape[0]])
    {
        public override unsafe void ReadRows(int first, int count, Span<float> destination)
        {
            Check(first, count, destination.Length, (long)count * Columns);
            if (destination.IsEmpty)
            {
                return;
            }

            var storage = tensor.Storage;
            if (storage is IHostStorage host && !storage.Evicted)
            {
                fixed (float* source = host.HostMemory)
                fixed (float* target = destination)
                {
                    Gather(source + first, Rows, target, Columns, count);
                }

                return;
            }

            // The columns gathered on the device, so only they come to the host.
            var backend = tensor.Backend;
            var part = backend.Allocate(destination.Length, zeroed: false);
            float[] gathered = ArrayPool<float>.Shared.Rent(destination.Length);
            try
            {
                backend.Copy2D(storage, first, Rows, part, 0, count, Columns, count, accumulate: false);
                backend.DownloadRange(part, 0, gathered.AsSpan(0, destination.Length));
                fixed (float* source = gathered)
                fixed (float* target = destination)
                {
                    Gather(source, count, target, Columns, count);
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(gathered);
                part.Release();
            }
        }
    }

    // target [columns, rows] = the first `columns` columns of source [rows, stride], in tiles that stay in cache.
    internal static unsafe void Gather(float* source, int stride, float* target, int rows, int columns)
    {
        nint from = (nint)source, to = (nint)target;
        HostParallel.For(rows, Math.Max(1, (1 << 16) / Math.Max(1, columns)), (r0, r1) =>
        {
            const int Tile = 64;
            for (int t0 = r0; t0 < r1; t0 += Tile)
            {
                int t1 = Math.Min(r1, t0 + Tile);
                for (int c0 = 0; c0 < columns; c0 += Tile)
                {
                    int c1 = Math.Min(columns, c0 + Tile);
                    for (int r = t0; r < t1; r++)
                    {
                        float* row = (float*)from + (long)r * stride, column = (float*)to + r;
                        for (int c = c0; c < c1; c++)
                        {
                            column[(long)c * rows] = row[c];
                        }
                    }
                }
            }
        });
    }

    private sealed class Kept(string name, StoredWeight weight) : SavedTensor(name, [weight.Columns, weight.Rows])
    {
        private StoredScaling? _scaling;

        public override ElementType? StoredType => weight.Type;

        public override StoredScaling? ReadScaling() => _scaling ??= weight.ReadScaling();

        public override void ReadStoredRows(int first, int count, Span<byte> destination) => weight.ReadStoredRows(first, count, destination);

        public override void ReadRows(int first, int count, Span<float> destination)
        {
            Check(first, count, destination.Length, (long)count * Columns);
            WeightEncoding.DecodeRows(this, weight.Type, ReadScaling(), first, count, destination);
        }
    }

    private sealed class OfStore(string name, ITensorStore store, string stored) : SavedTensor(name, store.ShapeOf(stored))
    {
        private readonly IStoredWeightStore? _bytes = store as IStoredWeightStore;
        private float[]? _values;
        private byte[]? _stored;

        public override ElementType? StoredType => _bytes?.StoredTypeOf(stored);

        public override StoredScaling? ReadScaling() => _bytes?.ScalingOf(stored);

        public override void ReadStoredRows(int first, int count, Span<byte> destination)
        {
            var type = StoredType ?? throw new NotSupportedException($"'{stored}' is not stored in a type whose bytes are handed out.");
            long rowBytes = type.ByteCount(Columns);
            Check(first, count, destination.Length, count * rowBytes);
            if (_stored is null && _bytes!.ReadStoredRows(stored, first, count, destination))
            {
                return;
            }

            if (_stored is null)                                            // a store that hands out whole tensors only
            {
                var whole = new byte[checked((int)(Rows * rowBytes))];
                _stored = _bytes!.ReadStored(stored, whole) ? whole : throw new InvalidDataException($"The stored bytes of '{stored}' could not be read.");
            }

            _stored.AsSpan(checked((int)(first * rowBytes)), destination.Length).CopyTo(destination);
        }

        public override ReadOnlySpan<float> RowsInPlace(int first, int count) => _values is { } read ? read.AsSpan(checked(first * Columns), checked(count * Columns)) : default;

        public override void ReadRows(int first, int count, Span<float> destination)
        {
            Check(first, count, destination.Length, (long)count * Columns);
            if (_values is null && Shape.Count > 1 && store.ReadRows(stored, first, count, destination))
            {
                return;
            }

            _values ??= store.Read(stored);
            RowsInPlace(first, count).CopyTo(destination);
        }

        public override void Release() => (_values, _stored) = (null, null);
    }

    private sealed class Adapted(SavedTensor weight, ILinearLayer layer, ILinearAdapter adapter) : SavedTensor(weight.Name, weight.Shape)
    {
        private ILinearAdapter? _here;                                       // the adapter's tensors in host memory
        private float[]? _merged;                                            // the whole weight, for an adapter that has no part

        public override ReadOnlySpan<float> RowsInPlace(int first, int count) => _merged is { } whole ? whole.AsSpan(checked(first * Columns), checked(count * Columns)) : default;

        public override void ReadRows(int first, int count, Span<float> destination)
        {
            Check(first, count, destination.Length, (long)count * Columns);
            _here ??= adapter.MoveTo(static t => Tensor.Persistent(t.ToArray(), [.. t.Shape], Device.Cpu));
            if (_merged is null)
            {
                using (Autograd.NoGrad())
                using (new TensorScope())
                {
                    if (_here.ForOutputs(first, count) is { } part)
                    {
                        Merge(part, first, count, destination);
                        return;
                    }

                    var whole = GC.AllocateUninitializedArray<float>(checked(Rows * Columns));
                    Merge(_here, 0, Rows, whole);
                    _merged = whole;
                }
            }

            RowsInPlace(first, count).CopyTo(destination);
        }

        // Outputs first.. merged as the layer merges them, [inputs, count] on the CPU, and turned back into the file's rows.
        private unsafe void Merge(ILinearAdapter part, int first, int count, Span<float> destination)
        {
            weight.ReadRows(first, count, destination);
            using var values = Tensor.Empty([Columns, count], Device.Cpu);
            fixed (float* rows = destination)
            {
                fixed (float* target = ((IHostStorage)values.Storage).HostMemory)
                {
                    Gather(rows, Columns, target, count, Columns);
                }

                using var merged = part.Merge(layer, values);
                fixed (float* source = ((IHostStorage)merged.Storage).HostMemory)
                {
                    Gather(source, count, rows, Columns, count);
                }
            }
        }

        public override void Release()
        {
            weight.Release();
            _merged = null;
            foreach (var tensor in _here?.Parameters ?? [])
            {
                tensor.Dispose();
            }

            (_here as IDisposable)?.Dispose();
            _here = null;
        }
    }
}
