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

    // The rows from `first` on as columns, `stride` values from one to the next: destination[c · stride + r]. For a file that
    // stores the matrix the other way round, a source whose rows are the columns of what it holds gives them as they lie.
    internal virtual void ReadTurned(int first, int count, Span<float> destination, int stride)
    {
        var values = RowsInPlace(first, count);
        float[]? buffer = null;
        try
        {
            if (values.IsEmpty && count > 0 && Columns > 0)
            {
                buffer = ArrayPool<float>.Shared.Rent(checked(count * Columns));
                var read = buffer.AsSpan(0, count * Columns);
                ReadRows(first, count, read);
                values = read;
            }

            MatrixPieces.Transpose(values, Columns, destination, stride, count, Columns);
        }
        finally
        {
            if (buffer is not null)
            {
                ArrayPool<float>.Shared.Return(buffer);
            }
        }
    }

    // The same [columns, count] on the device the source's own values are on, which stay there; false, having written nothing,
    // when they are elsewhere or do not lie that way.
    internal virtual bool GatherTurned(int first, int count, Storage destination) => false;

    // The rows from `first` on as they are, on the device the source's own values are on; false as GatherTurned is.
    internal virtual bool GatherRows(int first, int count, Storage destination) => false;

    // Whether an adapter is folded into the values, so the stored bytes of the weight no longer hold it.
    internal virtual bool Changed => false;

    // Whether its columns are in another order than the stored blocks, which no longer hold them.
    internal virtual bool Rearranged => false;

    /// <summary>The dtype it is stored in where its bytes are copied as they are, whatever they hold.</summary>
    internal virtual SafeTensorDType? Stored => null;

    // Whether it is matrices one on another that take a type as a matrix does, though the file holds them as one tensor.
    internal virtual bool Stacked => false;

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

        return ReferenceEquals(tensor.ElementType, ElementType.Float32) ? transposed ? new Transposed(name, tensor) : new Whole(name, [.. tensor.Shape], tensor)
            : From(name, transposed ? [tensor.Shape[1], tensor.Shape[0]] : [.. tensor.Shape],
                () => transposed ? HostParallel.Transpose(tensor.ToArray(), tensor.Shape[0], tensor.Shape[1]) : tensor.ToArray());
    }

    /// <summary>
    /// The values of <paramref name="tensor"/>, read from its device a piece at a time, under a <paramref name="shape"/> of
    /// their number other than its own (a kernel held flat that a file stores [outputs, inputs, height, width]).
    /// </summary>
    /// <param name="name">The name in the file.</param>
    /// <param name="tensor">The tensor.</param>
    /// <param name="shape">The shape in the file, outermost first.</param>
    public static SavedTensor From(string name, Tensor tensor, IReadOnlyList<int> shape)
    {
        ArgumentNullException.ThrowIfNull(tensor);
        ArgumentNullException.ThrowIfNull(shape);
        return shape.Aggregate(1L, (a, b) => a * b) != tensor.Size
            ? throw new ArgumentException($"'{name}': the {tensor.Size} values of {Tensor.FormatShape(tensor.Shape)} do not fill [{string.Join(", ", shape)}].", nameof(shape))
            : ReferenceEquals(tensor.ElementType, ElementType.Float32) ? new Whole(name, shape, tensor) : From(name, shape, tensor.ToArray);
    }

    /// <summary>
    /// The weights of <paramref name="outputs"/> outputs of <paramref name="layer"/> from <paramref name="firstOutput"/> on,
    /// [outputs, inputs] in the file, without its bias or adapter: read a piece of outputs at a time
    /// (<see cref="ILinearLayer.ReadOutputs"/>), however the layer holds them. A layer that gives its weights whole only is
    /// read once, whole, and held while the tensor is written.
    /// </summary>
    /// <param name="name">The name in the file.</param>
    /// <param name="layer">The layer.</param>
    /// <param name="firstOutput">The first output (several projections held side by side in one layer).</param>
    /// <param name="outputs">How many; null for all from <paramref name="firstOutput"/>.</param>
    public static SavedTensor From(string name, ILinearLayer layer, int firstOutput = 0, int? outputs = null)
    {
        ArgumentNullException.ThrowIfNull(layer);
        int count = outputs ?? layer.OutFeatures - firstOutput;
        return firstOutput < 0 || count < 0 || firstOutput > layer.OutFeatures - count
            ? throw new ArgumentOutOfRangeException(nameof(outputs), $"'{name}': outputs [{firstOutput}, {firstOutput + (long)count}) of a layer of {layer.OutFeatures}.")
            : new OfLayer(name, layer, firstOutput, count);
    }

    /// <summary>
    /// The transpose of <paramref name="matrix"/>, for a file that stores a weight the other way round than it is read: a
    /// file one can seek in is written a piece of <paramref name="matrix"/>'s rows at a time, each read once; any other reads
    /// all its rows again for each piece of the transpose.
    /// </summary>
    public static SavedTensor Turned(SavedTensor matrix)
    {
        ArgumentNullException.ThrowIfNull(matrix);
        return matrix.Shape.Count == 2 ? new TurnedMatrix(matrix) : throw new ArgumentException($"'{matrix.Name}' [{string.Join(", ", matrix.Shape)}] is no matrix.", nameof(matrix));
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
    /// <param name="weight">The layer's weight without the adapter.</param>
    /// <param name="layer">The layer.</param>
    /// <param name="adapter">Its adapter.</param>
    /// <param name="device">Where the pieces are folded: the CPU (null), or the device the adapter is on.</param>
    public static SavedTensor Merged(SavedTensor weight, ILinearLayer layer, ILinearAdapter adapter, Device? device = null)
    {
        ArgumentNullException.ThrowIfNull(weight);
        ArgumentNullException.ThrowIfNull(layer);
        ArgumentNullException.ThrowIfNull(adapter);
        return new Adapted(weight, layer, adapter, device ?? Device.Cpu);
    }

    // `weight` as the layer holds it, [inputs, outputs], with its adapter folded in: a piece of inputs at a time where the
    // adapter has such a part (ILinearAdapter.ForInputs), so that the file is written in order, else by outputs, turned.
    internal static SavedTensor MergedByInputs(SavedTensor weight, ILinearLayer layer, ILinearAdapter adapter, Device? device = null)
    {
        using var grad = Autograd.NoGrad();
        using var scope = new TensorScope();
        return weight.Rows > 0 && adapter.ForInputs(0, weight.Rows) is not null ? new AdaptedInputs(weight, layer, adapter, device ?? Device.Cpu)
            : Turned(Merged(Turned(weight), layer, adapter, device));
    }

    /// <summary>Every value, row-major, read a piece at a time into one array: for what takes the tensor whole.</summary>
    public float[] ToArray()
    {
        var values = GC.AllocateUninitializedArray<float>(checked(Rows * Columns));
        int piece = ComputeResources.WeightPieceRows((long)Columns * sizeof(float), Rows);
        for (int first = 0; first < Rows && Columns > 0; first += piece)
        {
            int count = Math.Min(piece, Rows - first);
            ReadRows(first, count, values.AsSpan(first * Columns, count * Columns));
        }

        return values;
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

    private sealed class Whole(string name, IReadOnlyList<int> shape, Tensor tensor) : SavedTensor(name, shape)
    {
        public override ReadOnlySpan<float> RowsInPlace(int first, int count) =>
            tensor.Storage is IHostStorage host && !tensor.Storage.Evicted ? host.HostMemory.Slice(checked(first * Columns), checked(count * Columns)) : default;

        public override void ReadRows(int first, int count, Span<float> destination)
        {
            Check(first, count, destination.Length, (long)count * Columns);
            tensor.CopyTo(destination, checked(first * Columns));
        }

        internal override bool GatherRows(int first, int count, Storage destination)
        {
            if (DeferredTensors.IsDeferred(tensor) || !ReferenceEquals(tensor.Backend, destination.Backend))
            {
                return false;
            }

            tensor.Backend.Copy2D(tensor.Storage, checked(first * Columns), Columns, destination, 0, Columns, count, Columns, accumulate: false);
            return true;
        }
    }

    // A matrix [inputs, outputs] read by its columns: gathered on the device, so only they come to the host.
    private sealed class Transposed(string name, Tensor tensor) : SavedTensor(name, [tensor.Shape[1], tensor.Shape[0]])
    {
        public override void ReadRows(int first, int count, Span<float> destination)
        {
            Check(first, count, destination.Length, (long)count * Columns);
            MatrixPieces.ReadColumns(tensor, first, count, destination);
        }

        internal override bool GatherTurned(int first, int count, Storage destination) => MatrixPieces.GatherColumns(tensor, first, count, destination);
    }

    private sealed class OfLayer(string name, ILinearLayer layer, int firstOutput, int outputs) : SavedTensor(name, [outputs, layer.InFeatures])
    {
        private float[]? _values;                                            // of every output, from a layer that gives them whole only

        public override ReadOnlySpan<float> RowsInPlace(int first, int count) =>
            _values is { } read ? read.AsSpan(checked((firstOutput + first) * Columns), checked(count * Columns)) : default;

        public override void ReadRows(int first, int count, Span<float> destination)
        {
            Check(first, count, destination.Length, (long)count * Columns);
            if (_values is null && layer.ReadOutputs(firstOutput + first, count, destination))
            {
                return;
            }

            _values ??= HostParallel.Transpose(layer.WeightValues(), layer.InFeatures, layer.OutFeatures);
            RowsInPlace(first, count).CopyTo(destination);
        }

        internal override bool GatherTurned(int first, int count, Storage destination) =>
            _values is null && layer is Layers.Linear linear && linear.ExpandOutputs(firstOutput + first, count, destination);

        internal override void ReadTurned(int first, int count, Span<float> destination, int stride)
        {
            if (_values is null && layer is Layers.Linear linear && count > 0)
            {
                using var part = Tensor.Empty([Columns, count], linear.Device, track: false);
                if (GatherTurned(first, count, part.Storage))
                {
                    Put(part, destination, stride);
                    return;
                }
            }

            base.ReadTurned(first, count, destination, stride);
        }

        public override void Release() => _values = null;
    }

    // A matrix whose rows are the columns of `source`.
    internal sealed class TurnedMatrix(SavedTensor source) : SavedTensor(source.Name, [source.Shape[1], source.Shape[0]])
    {
        public SavedTensor Source => source;

        internal override bool Changed => source.Changed;

        public override void ReadRows(int first, int count, Span<float> destination)
        {
            Check(first, count, destination.Length, (long)count * Columns);
            if (destination.IsEmpty)
            {
                return;
            }

            int piece = Math.Min(source.Rows, ComputeResources.WeightPieceRows((long)source.Columns * sizeof(float), source.Rows));
            float[]? buffer = null;
            try
            {
                for (int row = 0; row < source.Rows; row += piece)
                {
                    int n = Math.Min(piece, source.Rows - row);
                    var values = source.RowsInPlace(row, n);
                    if (values.IsEmpty)
                    {
                        buffer ??= ArrayPool<float>.Shared.Rent(checked(piece * source.Columns));
                        var read = buffer.AsSpan(0, n * source.Columns);
                        source.ReadRows(row, n, read);
                        values = read;
                    }

                    MatrixPieces.Transpose(values[first..], source.Columns, destination[row..], source.Rows, n, count);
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

        public override void Release() => source.Release();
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
            weight.ReadColumns(first, count, destination);
        }
    }

    /// <summary>
    /// The tensor <paramref name="name"/> [<paramref name="shape"/>] put together from the matrices a model holds of it: each of
    /// <paramref name="parts"/> has the rows its slice names. Written as one tensor again, the stored bytes copied where every
    /// part is stored in one type.
    /// </summary>
    /// <exception cref="InvalidDataException">A row of the tensor is in no part, or in two.</exception>
    internal static SavedTensor Joined(string name, IReadOnlyList<int> shape, IReadOnlyList<(TensorSlice Slice, SavedTensor Values)> parts) => new Stack(name, shape, parts);

    /// <summary>
    /// The tensors with those a slice places inside a larger one put together, each larger one where its first part was
    /// (<see cref="Joined"/>); one with no slice is itself.
    /// </summary>
    internal static List<SavedTensor> Together(IEnumerable<(SavedTensor Tensor, TensorSlice? Slice)> tensors)
    {
        var together = new List<SavedTensor>();
        var stacks = new Dictionary<string, (int At, int[] Shape, List<(TensorSlice, SavedTensor)> Parts)>(StringComparer.Ordinal);
        foreach (var (tensor, slice) in tensors)
        {
            if (slice is null)
            {
                together.Add(tensor);
                continue;
            }

            if (!stacks.TryGetValue(slice.Stored, out var stack))
            {
                stacks[slice.Stored] = stack = (together.Count, slice.StoredShape, []);
                together.Add(tensor);                                       // its place, filled below
            }

            stack.Parts.Add((slice, tensor));
        }

        foreach (var (name, stack) in stacks)
        {
            together[stack.At] = Joined(name, stack.Shape, stack.Parts);
        }

        return together;
    }

    /// <summary>
    /// <paramref name="tensor"/> with column c of every row at <paramref name="places"/>[c] (a vector's values are one row). Its
    /// stored bytes are moved where whole blocks move together; otherwise it has values only, encoded again in a type of blocks.
    /// </summary>
    /// <exception cref="InvalidDataException">The places are not every column once.</exception>
    internal static SavedTensor InOrder(SavedTensor tensor, IReadOnlyList<int> places) => new Reordered(tensor, places);

    /// <summary>A list of whole numbers, written as they are ("I64") whatever type the weights are written in.</summary>
    internal static SavedTensor OfNumbers(string name, IReadOnlyList<long> values) => new WholeNumbers(name, [.. values]);

    private sealed class Stack : SavedTensor
    {
        private readonly SavedTensor[] _parts;
        private readonly int[] _part, _row;                             // each row of the last dimension: the part that has it, and where in it
        private readonly int _width, _each;
        private readonly ElementType? _type;

        public Stack(string name, IReadOnlyList<int> shape, IReadOnlyList<(TensorSlice Slice, SavedTensor Values)> parts)
            : base(name, shape)
        {
            _width = shape[^1];
            _each = Columns / _width;
            _parts = [.. parts.Select(p => p.Values)];
            _part = new int[checked(Rows * _each)];
            _row = new int[_part.Length];
            Array.Fill(_part, -1);
            for (int p = 0; p < _parts.Length; p++)
            {
                if (_parts[p].Rows != parts[p].Slice.Shape[0] || _parts[p].Columns != _width)
                {
                    throw new InvalidDataException($"'{_parts[p].Name}' [{string.Join(", ", _parts[p].Shape)}] is not the {parts[p].Slice.Shape[0]} rows of {_width} that '{name}' [{string.Join(", ", shape)}] takes of it.");
                }

                int r = 0;
                foreach (long at in parts[p].Slice.StoredRows())
                {
                    if (at >= _part.Length || _part[at] >= 0)
                    {
                        throw new InvalidDataException($"'{_parts[p].Name}' does not fit '{name}' [{string.Join(", ", shape)}] at row {at}.");
                    }

                    (_part[at], _row[at]) = (p, r++);
                }
            }

            if (Array.IndexOf(_part, -1) is >= 0 and var missing)
            {
                throw new InvalidDataException($"Row {missing} of '{name}' [{string.Join(", ", shape)}] is in no weight of the model.");
            }

            _type = _parts[0].StoredType is { } type && _width % type.BlockSize == 0 && _parts.All(p => ReferenceEquals(p.StoredType, type) && p.ReadScaling() is null) ? type : null;
        }

        public override ElementType? StoredType => _type;

        internal override bool Changed => Array.Exists(_parts, part => part.Changed);

        internal override bool Rearranged => Array.Exists(_parts, part => part.Rearranged);

        // One matrix whose rows are in another order takes a type as any matrix does.
        internal override bool Stacked => Shape.Count > 2;

        public override void ReadRows(int first, int count, Span<float> destination)
        {
            Check(first, count, destination.Length, (long)count * Columns);
            for (int at = first * _each, end = at + count * _each, written = 0; at < end;)
            {
                int run = Run(at, end), values = run * _width;
                _parts[_part[at]].ReadRows(_row[at], run, destination.Slice(written, values));
                (at, written) = (at + run, written + values);
            }
        }

        public override void ReadStoredRows(int first, int count, Span<byte> destination)
        {
            var type = _type ?? throw new NotSupportedException($"The parts of '{Name}' are not stored in one type.");
            Check(first, count, destination.Length, type.ByteCount((long)count * Columns));
            int line = checked((int)type.ByteCount(_width));
            for (int at = first * _each, end = at + count * _each, written = 0; at < end;)
            {
                int run = Run(at, end), bytes = run * line;
                _parts[_part[at]].ReadStoredRows(_row[at], run, destination.Slice(written, bytes));
                (at, written) = (at + run, written + bytes);
            }
        }

        // The rows from `at` on that follow one another in one part.
        private int Run(int at, int end)
        {
            int run = 1;
            while (at + run < end && _part[at + run] == _part[at] && _row[at + run] == _row[at] + run)
            {
                run++;
            }

            return run;
        }

        public override void Release()
        {
            foreach (var part in _parts)
            {
                part.Release();
            }
        }
    }

    private sealed class Reordered : SavedTensor
    {
        private readonly SavedTensor _source;
        private readonly (int From, int To, int Count)[] _runs;             // columns that stay side by side
        private readonly ElementType? _type;

        public Reordered(SavedTensor source, IReadOnlyList<int> places)
            : base(source.Name, source.Shape)
        {
            if (places.Count != Columns || !places.Order().SequenceEqual(Enumerable.Range(0, Columns)))
            {
                throw new InvalidDataException($"The {places.Count} places given for the columns of '{Name}' [{string.Join(", ", Shape)}] are not each of its {Columns} once.");
            }

            _source = source;
            var runs = new List<(int From, int To, int Count)>();
            for (int from = 0, count; from < places.Count; from += count)
            {
                count = 1;
                while (from + count < places.Count && places[from + count] == places[from] + count)
                {
                    count++;
                }

                runs.Add((from, places[from], count));
            }

            _runs = [.. runs];
            _type = source.StoredType is { } type && source.ReadScaling() is null && WeightEncoding.WholeRows(type, Columns) && WeightEncoding.Unit(type) is var unit
                && runs.TrueForAll(r => r.From % unit == 0 && r.To % unit == 0 && r.Count % unit == 0) ? type : null;
        }

        public override ElementType? StoredType => _type;

        internal override bool Changed => _source.Changed;

        internal override bool Rearranged => _type is null && _source.StoredType is not null;

        public override void ReadRows(int first, int count, Span<float> destination)
        {
            Check(first, count, destination.Length, (long)count * Columns);
            float[]? buffer = null;
            try
            {
                var values = _source.RowsInPlace(first, count);
                if (values.IsEmpty && !destination.IsEmpty)
                {
                    buffer = ArrayPool<float>.Shared.Rent(destination.Length);
                    var read = buffer.AsSpan(0, destination.Length);
                    _source.ReadRows(first, count, read);
                    values = read;
                }

                Place(values, destination, Columns, 1);
            }
            finally
            {
                if (buffer is not null)
                {
                    ArrayPool<float>.Shared.Return(buffer);
                }
            }
        }

        public override void ReadStoredRows(int first, int count, Span<byte> destination)
        {
            var type = _type ?? throw new NotSupportedException($"The columns of '{Name}' are in another order than its stored blocks.");
            Check(first, count, destination.Length, type.ByteCount((long)count * Columns));
            byte[] buffer = ArrayPool<byte>.Shared.Rent(destination.Length);
            try
            {
                var read = buffer.AsSpan(0, destination.Length);
                _source.ReadStoredRows(first, count, read);
                int unit = WeightEncoding.Unit(type);
                Place<byte>(read, destination, Columns / unit * checked((int)type.ByteCount(unit)), unit, checked((int)type.ByteCount(unit)));
            }
            finally
            {
                ArrayPool<byte>.Shared.Return(buffer);
            }
        }

        // Each line's runs where they go; `unit` columns are `size` items.
        private void Place<T>(ReadOnlySpan<T> from, Span<T> to, int line, int unit, int size = 1)
        {
            for (int start = 0; start < to.Length; start += line)
            {
                foreach (var run in _runs)
                {
                    from.Slice(start + run.From / unit * size, run.Count / unit * size).CopyTo(to[(start + run.To / unit * size)..]);
                }
            }
        }

        public override void Release() => _source.Release();
    }

    private sealed class WholeNumbers(string name, long[] values) : SavedTensor(name, [values.Length])
    {
        internal override SafeTensorDType Stored { get; } = SafeTensorTypes.For(ElementType.Int64)
            ?? throw new NotRegisteredException(nameof(SafeTensorTypes), ElementType.Int64.Name, SafeTensorTypes.Names, $"'{name}' is a list of whole numbers, and no safetensors dtype is registered for {ElementType.Int64.Name}.");

        public override ElementType StoredType => Stored.Type;

        public override void ReadRows(int first, int count, Span<float> destination)
        {
            for (int i = 0; i < destination.Length; i++)
            {
                destination[i] = values[first * Columns + i];
            }
        }

        public override void ReadStoredRows(int first, int count, Span<byte> destination)
        {
            for (int i = 0; i < destination.Length / sizeof(long); i++)
            {
                System.Buffers.Binary.BinaryPrimitives.WriteInt64LittleEndian(destination[(i * sizeof(long))..], values[first * Columns + i]);
            }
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
            Check(first, count, destination.Length, type.ByteCount((long)count * Columns));
            if (_stored is null && _bytes!.ReadStoredRows(stored, first, count, destination))
            {
                return;
            }

            if (_stored is null)                                            // a store that hands out whole tensors only
            {
                var whole = new byte[checked((int)type.ByteCount((long)Rows * Columns))];
                _stored = _bytes!.ReadStored(stored, whole) ? whole : throw new InvalidDataException($"The stored bytes of '{stored}' could not be read.");
            }

            _stored.AsSpan(checked((int)type.ByteCount((long)first * Columns)), destination.Length).CopyTo(destination);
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

    // A tensor [rows, count] of any device as rows `stride` values apart.
    private static void Put(Tensor part, Span<float> destination, int stride)
    {
        int rows = part.Shape[0], count = part.Shape[1];
        if (stride == count)
        {
            part.CopyTo(destination[..part.Size], 0);
            return;
        }

        float[]? buffer = null;
        try
        {
            ReadOnlySpan<float> values;
            if (part.Storage is IHostStorage host && !part.Storage.Evicted)
            {
                values = host.HostMemory;
            }
            else
            {
                buffer = ArrayPool<float>.Shared.Rent(part.Size);
                part.CopyTo(buffer.AsSpan(0, part.Size), 0);
                values = buffer;
            }

            for (int r = 0; r < rows; r++)
            {
                values.Slice(r * count, count).CopyTo(destination[checked(r * stride)..]);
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

    private static ILinearAdapter OnHost(ILinearAdapter adapter) => adapter.MoveTo(static t => Tensor.Persistent(t.ToArray(), [.. t.Shape], Device.Cpu));

    // Lets go of the tensors OnHost made.
    private static void Free(ILinearAdapter? adapter)
    {
        foreach (var tensor in adapter?.Parameters ?? [])
        {
            tensor.Dispose();
        }

        (adapter as IDisposable)?.Dispose();
    }

    // The matrices a merge holds at once besides what it reads and gives (the weight, the adapter's product, scaled, their
    // sum): so many times fewer rows or columns are merged together, and all of them take a piece.
    private const int HeldByMerge = 4;

    // How many of the `left` rows (or columns) of `rowBytes` from `first` on are merged together: a share of a piece that ends
    // where a packed format's groups do, so none is expanded twice, and never one alone, whose product or norm a device adds in
    // another order than one among others: what is written would depend on the pieces.
    private static int Together(long rowBytes, int first, int left)
    {
        const int Group = Int4Weight.GroupSize;
        int n = ComputeResources.WeightPieceRows(rowBytes * HeldByMerge, left, Group) - first % Group;
        n += n == 1 ? Group : 0;
        n += left - n == 1 ? 1 : 0;
        return Math.Min(n, left);
    }

    private sealed class AdaptedInputs(SavedTensor weight, ILinearLayer layer, ILinearAdapter adapter, Device device) : SavedTensor(weight.Name, weight.Shape)
    {
        private readonly bool _copied = device == Device.Cpu;
        private ILinearAdapter? _here;

        internal override bool Changed => true;

        public override void ReadRows(int first, int count, Span<float> destination)
        {
            Check(first, count, destination.Length, (long)count * Columns);
            if (count == 1 && Rows > 1)
            {
                int from = Math.Max(0, first - 1);                          // with a neighbour (Together)
                float[] pair = ArrayPool<float>.Shared.Rent(checked(2 * Columns));
                try
                {
                    ReadRows(from, 2, pair.AsSpan(0, 2 * Columns));
                    pair.AsSpan((first - from) * Columns, Columns).CopyTo(destination);
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(pair);
                }

                return;
            }

            _here ??= _copied ? OnHost(adapter) : adapter;
            bool read = false;
            for (int at = 0, n; at < count; at += n)
            {
                n = Together((long)Columns * sizeof(float), first + at, count - at);
                using var grad = Autograd.NoGrad();
                using var scope = new TensorScope();
                var rows = destination.Slice(at * Columns, n * Columns);
                using var values = Tensor.Empty([n, Columns], device);
                if (read || !weight.GatherRows(first + at, n, values.Storage))
                {
                    if (!read)
                    {
                        read = true;
                        weight.ReadRows(first + at, count - at, destination[(at * Columns)..]);
                    }

                    values.Backend.UploadRange(rows, values.Storage, 0);
                }

                using var merged = _here.ForInputs(first + at, n)!.Merge(layer, values);
                merged.CopyTo(rows, 0);
            }
        }

        public override void Release()
        {
            weight.Release();
            if (_copied)
            {
                Free(_here);
            }

            _here = null;
        }
    }

    private sealed class Adapted(SavedTensor weight, ILinearLayer layer, ILinearAdapter adapter, Device device) : SavedTensor(weight.Name, weight.Shape)
    {
        private readonly bool _copied = device == Device.Cpu;
        private ILinearAdapter? _here;                                       // the adapter's tensors: copies in host memory, or itself
        private float[]? _merged;                                            // the whole weight, for an adapter that has no part

        internal override bool Changed => true;

        public override ReadOnlySpan<float> RowsInPlace(int first, int count) => _merged is { } whole ? whole.AsSpan(checked(first * Columns), checked(count * Columns)) : default;

        public override void ReadRows(int first, int count, Span<float> destination)
        {
            Check(first, count, destination.Length, (long)count * Columns);
            if (!MergedWhole(first, count))
            {
                Merge(first, count, destination, Columns, turned: false);
                return;
            }

            RowsInPlace(first, count).CopyTo(destination);
        }

        internal override void ReadTurned(int first, int count, Span<float> destination, int stride)
        {
            if (!MergedWhole(first, count) && (count > 1 || Rows == 1))
            {
                Merge(first, count, destination, stride, turned: true);
                return;
            }

            base.ReadTurned(first, count, destination, stride);
        }

        // Whether the weight is merged whole, for an adapter that has no part: then it is.
        private bool MergedWhole(int first, int count)
        {
            _here ??= _copied ? OnHost(adapter) : adapter;
            if (_merged is not null || count == 0)
            {
                return _merged is not null;
            }

            using (Autograd.NoGrad())
            using (new TensorScope())
            {
                if (_here.ForOutputs(first, count) is not null)
                {
                    return false;
                }

                var whole = GC.AllocateUninitializedArray<float>(checked(Rows * Columns));
                weight.ReadRows(0, Rows, whole);
                using var values = Tensor.Empty([Columns, Rows], device);
                Take(whole, Columns, turned: false, values);
                using var merged = _here.Merge(layer, values);
                MatrixPieces.ReadColumns(merged, 0, Rows, whole);
                _merged = whole;
                return true;
            }
        }

        // Outputs first.. merged as the layer merges them ([inputs, outputs]), a part at a time, into the file's rows or, turned,
        // its columns. The weight is gathered on the device where it is on it, else read into `destination` and merged there.
        private void Merge(int first, int count, Span<float> destination, int stride, bool turned)
        {
            if (count == 1 && Rows > 1)
            {
                MergeOne(first, destination);
                return;
            }

            bool read = false;
            for (int at = 0, n; at < count; at += n)
            {
                n = Together((long)Columns * sizeof(float), first + at, count - at);
                using var grad = Autograd.NoGrad();
                using var scope = new TensorScope();
                using var values = Tensor.Empty([Columns, n], device);
                var part = destination[(turned ? at : at * Columns)..];
                if (read || !weight.GatherTurned(first + at, n, values.Storage))
                {
                    if (!read)
                    {
                        read = true;
                        if (turned)
                        {
                            weight.ReadTurned(first + at, count - at, part, stride);
                        }
                        else
                        {
                            weight.ReadRows(first + at, count - at, part[..((count - at) * Columns)]);
                        }
                    }

                    Take(part, stride, turned, values);
                }

                using var merged = _here!.ForOutputs(first + at, n)!.Merge(layer, values);
                if (turned)
                {
                    Put(merged, part, stride);
                }
                else
                {
                    MatrixPieces.ReadColumns(merged, 0, n, part[..(n * Columns)]);
                }
            }
        }

        // One output of several, merged with a neighbour (Together).
        private void MergeOne(int row, Span<float> destination)
        {
            int first = Math.Max(0, row - 1);
            float[] pair = ArrayPool<float>.Shared.Rent(checked(2 * Columns));
            try
            {
                ReadRows(first, 2, pair.AsSpan(0, 2 * Columns));
                pair.AsSpan((row - first) * Columns, Columns).CopyTo(destination);
            }
            finally
            {
                ArrayPool<float>.Shared.Return(pair);
            }
        }

        // values [inputs, n] from the outputs read: rows of `stride`, or, turned, the first n columns of such rows.
        private static void Take(ReadOnlySpan<float> read, int stride, bool turned, Tensor values)
        {
            int inputs = values.Shape[0], n = values.Shape[1];
            float[]? buffer = values.Storage is IHostStorage ? null : ArrayPool<float>.Shared.Rent(values.Size);
            try
            {
                var to = buffer is null ? ((IHostStorage)values.Storage).HostMemory : buffer.AsSpan();
                if (turned)
                {
                    for (int i = 0; i < inputs; i++)
                    {
                        read.Slice(checked(i * stride), n).CopyTo(to[(i * n)..]);
                    }
                }
                else
                {
                    MatrixPieces.Transpose(read, stride, to, n, n, inputs);
                }

                if (buffer is not null)
                {
                    values.Backend.UploadRange(buffer.AsSpan(0, values.Size), values.Storage, 0);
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

        public override void Release()
        {
            weight.Release();
            _merged = null;
            if (_copied)
            {
                Free(_here);
            }

            _here = null;
        }
    }
}
