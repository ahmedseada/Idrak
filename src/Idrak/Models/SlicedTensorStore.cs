// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Runtime.InteropServices;
using Idrak.Models.Abstractions;

namespace Idrak.Models;

/// <summary>
/// Another store's tensors with matrices it keeps inside larger tensors (<see cref="TensorSlice"/>: an expert of a stack of
/// them, a projection stored in turns with another) shown as tensors of their own. A slice is read by its own rows alone, in
/// whatever type the file stores the whole in: float32 values, the stored bytes of a type of its own with its scales, bfloat16
/// bits, or its place in the file when its rows lie one after another. The tensors cut into slices are not among
/// <see cref="Names"/>; <see cref="Inner"/> has them as stored. Every other tensor is the inner store's, unchanged.
/// </summary>
/// <example>
/// <code>
/// // Expert 3 of a stack [experts, rows, columns], read without the others:
/// var shown = new SlicedTensorStore(checkpoint, [TensorSlice.Rows("expert.3.weight", "experts", [8, 64, 32], first: 3 * 64, count: 64)]);
/// float[] weights = shown.Read("expert.3.weight");
/// </code>
/// </example>
public sealed class SlicedTensorStore : IBFloat16TensorStore, IStoredWeightStore, IMappedTensorStore
{
    private readonly ITensorStore _inner;
    private readonly IBFloat16TensorStore? _bits;
    private readonly IStoredWeightStore? _typed;
    private readonly Dictionary<string, TensorSlice> _slices;
    private readonly HashSet<string> _cut;
    private readonly bool _ownsInner;

    /// <summary>Shows <paramref name="slices"/> beside the tensors of <paramref name="inner"/> they do not cut.</summary>
    /// <param name="inner">The store the tensors are read from.</param>
    /// <param name="slices">The matrices shown as tensors of their own.</param>
    /// <param name="ownsInner">Whether disposing this store disposes <paramref name="inner"/>.</param>
    /// <exception cref="InvalidDataException">A slice of a tensor the store lacks, of another shape than the store's, or with rows it does not have.</exception>
    public SlicedTensorStore(ITensorStore inner, IEnumerable<TensorSlice> slices, bool ownsInner = true)
    {
        ArgumentNullException.ThrowIfNull(inner);
        ArgumentNullException.ThrowIfNull(slices);
        (_inner, _bits, _typed, _ownsInner) = (inner, inner as IBFloat16TensorStore, inner as IStoredWeightStore, ownsInner);
        _slices = new(StringComparer.Ordinal);
        _cut = new(StringComparer.Ordinal);
        foreach (var slice in slices)
        {
            for (var part = slice; part is not null; part = part.Next)
            {
                if (_cut.Add(part.Stored) && (!inner.Contains(part.Stored) || !inner.ShapeOf(part.Stored).AsSpan().SequenceEqual(part.StoredShape)))
                {
                    throw new InvalidDataException($"'{slice.Name}' is read from '{part.Stored}' [{string.Join(", ", part.StoredShape)}], which the checkpoint "
                        + (inner.Contains(part.Stored) ? $"stores as [{string.Join(", ", inner.ShapeOf(part.Stored))}]." : "does not have."));
                }

                if (part.Shape is not [_, var columns] || part.StoredShape.Length == 0 || columns != part.StoredShape[^1] || part.OwnRows is var rows && rows < 0
                    || part.Next is { Shape: not [_, _] } || part.Next is { } next && next.Shape[1] != columns || part.Run < 1 || part.First < 0
                    || rows > 0 && part.RowOf(rows - 1) >= TensorSlice.RowCount(part.StoredShape))
                {
                    throw new InvalidDataException($"'{slice.Name}' [{string.Join(", ", part.Shape)}] is not rows of '{part.Stored}' [{string.Join(", ", part.StoredShape)}]: {part.Describe()}.");
                }
            }

            if (!_slices.TryAdd(slice.Name, slice) || inner.Contains(slice.Name))
            {
                throw new InvalidDataException($"Two tensors are named '{slice.Name}'.");
            }
        }
    }

    /// <summary>The store the tensors are read from, with those cut into slices as they are stored.</summary>
    public ITensorStore Inner => _inner;

    /// <summary>The slice shown as <paramref name="name"/>, or null for a tensor of the inner store.</summary>
    public TensorSlice? SliceOf(string name) => _slices.GetValueOrDefault(name);

    /// <inheritdoc />
    public IEnumerable<string> Names => _inner.Names.Where(n => !_cut.Contains(n)).Concat(_slices.Keys);

    /// <inheritdoc />
    public bool Contains(string name) => _slices.ContainsKey(name) || !_cut.Contains(name) && _inner.Contains(name);

    /// <inheritdoc />
    public int[] ShapeOf(string name) => _slices.TryGetValue(name, out var slice) ? slice.Shape : _inner.ShapeOf(name);

    /// <inheritdoc />
    public WeightFormat? FormatOf(string name)
    {
        if (!_slices.TryGetValue(name, out var slice))
        {
            return _inner.FormatOf(name);
        }

        var format = _inner.FormatOf(slice.Stored);
        for (var part = slice.Next; part is not null; part = part.Next)
        {
            format = Equals(_inner.FormatOf(part.Stored), format) ? format : null;
        }

        return format;
    }

    /// <inheritdoc />
    public float[] Read(string name)
    {
        if (!_slices.TryGetValue(name, out var slice))
        {
            return _inner.Read(name);
        }

        var values = GC.AllocateUninitializedArray<float>(checked(slice.Shape[0] * slice.Shape[1]));
        ReadWhole(slice, values);
        return values;
    }

    /// <inheritdoc />
    public float[] ReadTransposed(string name)
    {
        if (!_slices.TryGetValue(name, out var slice))
        {
            return _inner.ReadTransposed(name);
        }

        var values = GC.AllocateUninitializedArray<float>(checked(slice.Shape[0] * slice.Shape[1]));
        ReadInto(name, transposed: true, values);
        return values;
    }

    /// <inheritdoc />
    public void ReadInto(string name, bool transposed, Span<float> destination)
    {
        if (!_slices.TryGetValue(name, out var slice))
        {
            _inner.ReadInto(name, transposed, destination);
            return;
        }

        int rows = slice.Shape[0], columns = slice.Shape[1];
        if (destination.Length != (long)rows * columns)
        {
            throw new ArgumentException($"'{name}' has {(long)rows * columns} values, the destination {destination.Length}.", nameof(destination));
        }

        if (!transposed)
        {
            ReadWhole(slice, destination);
        }
        else if (!destination.IsEmpty && !MatrixPieces.Fill(destination, columns, (outputs, first, count, piece) => outputs && ReadRows(name, first, count, piece)))
        {
            HostParallel.Transpose(Read(name), rows, columns).CopyTo(destination);   // a store that reads a tensor whole only
        }
    }

    /// <inheritdoc />
    /// <remarks>A slice's rows alone are read, one read for each run of them.</remarks>
    public bool ReadRows(string name, int first, int count, Span<float> destination)
    {
        if (!_slices.TryGetValue(name, out var slice))
        {
            return _inner.ReadRows(name, first, count, destination);
        }

        int columns = Check(slice, first, count);
        for (int done = 0; done < count;)
        {
            var (stored, at, rows) = Run(slice, first + done, count - done);
            if (!_inner.ReadValues(stored, at * columns, destination.Slice(done * columns, rows * columns)))
            {
                return done == 0 ? false : throw Partly(slice);
            }

            done += rows;
        }

        return true;
    }

    /// <inheritdoc />
    public bool ReadRows(string name, bool transposed, int first, int count, Span<float> destination) =>
        !_slices.ContainsKey(name) ? _inner.ReadRows(name, transposed, first, count, destination) : !transposed && ReadRows(name, first, count, destination);

    /// <inheritdoc />
    public bool ReadPart(string name, int axis, int first, int count, Span<float> destination) =>
        !_slices.ContainsKey(name) ? _inner.ReadPart(name, axis, first, count, destination) : axis == 0 && ReadRows(name, first, count, destination);

    /// <inheritdoc />
    public bool ReadValues(string name, long first, Span<float> destination)
    {
        if (!_slices.TryGetValue(name, out var slice))
        {
            return _inner.ReadValues(name, first, destination);
        }

        int columns = slice.Shape[1];
        return columns > 0 && first % columns == 0 && destination.Length % columns == 0 && ReadRows(name, checked((int)(first / columns)), destination.Length / columns, destination);
    }

    /// <inheritdoc />
    public bool SameValues(string first, string second) => !_slices.ContainsKey(first) && !_slices.ContainsKey(second) ? _inner.SameValues(first, second)
        : ShapeOf(first).AsSpan().SequenceEqual(ShapeOf(second)) && Read(first).AsSpan().SequenceEqual(Read(second));

    /// <inheritdoc />
    /// <remarks>The stored tensor's, with the rows the slice takes of it.</remarks>
    public string? IdentityOf(string name)
    {
        if (!_slices.TryGetValue(name, out var slice))
        {
            return _inner.IdentityOf(name);
        }

        string? identity = _inner.IdentityOf(slice.Stored);
        for (var part = slice.Next; part is not null && identity is not null; part = part.Next)
        {
            identity = _inner.IdentityOf(part.Stored) is { } stored ? $"{identity}|{stored}" : null;
        }

        return identity is null ? null : $"{identity}|{slice.Describe()} of {slice.Shape[1]}";
    }

    /// <inheritdoc />
    public unsafe bool ReadBFloat16(string name, bool transposed, Span<ushort> destination, int stride)
    {
        if (_bits is null || !_slices.TryGetValue(name, out var slice))
        {
            return _bits is not null && _bits.ReadBFloat16(name, transposed, destination, stride);
        }

        int rows = slice.Shape[0], columns = slice.Shape[1], resultRows = transposed ? columns : rows, resultColumns = transposed ? rows : columns;
        ArgumentOutOfRangeException.ThrowIfLessThan(stride, resultColumns);
        if (resultRows > 0 && destination.Length < (long)(resultRows - 1) * stride + resultColumns)
        {
            throw new ArgumentException($"{destination.Length} values cannot hold {resultRows} rows of {resultColumns} at a stride of {stride}.", nameof(destination));
        }

        if (rows == 0 || columns == 0)
        {
            return true;
        }

        if (!transposed && stride == columns)
        {
            return ReadBFloat16Rows(name, 0, rows, destination[..checked(rows * columns)]);
        }

        // A chunk of its rows at a time through one buffer, each placed as a matrix's own are.
        int chunk = Math.Min(Math.Max(1, (1 << 22) / columns), ComputeResources.WeightPieceRows((long)columns * sizeof(ushort), rows));
        byte[] buffer = ArrayPool<byte>.Shared.Rent(checked(chunk * columns * sizeof(ushort)));
        try
        {
            fixed (ushort* result = destination)
            {
                for (int first = 0; first < rows; first += chunk)
                {
                    int n = Math.Min(chunk, rows - first);
                    if (!ReadBFloat16Rows(name, first, n, MemoryMarshal.Cast<byte, ushort>(buffer.AsSpan(0, n * columns * sizeof(ushort)))))
                    {
                        return first == 0 ? false : throw Partly(slice);
                    }

                    SafeTensorsReader.PlaceBFloat16(buffer, n, columns, result, first, stride, transposed);
                }
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buffer);
        }

        return true;
    }

    /// <inheritdoc />
    public bool ReadBFloat16Rows(string name, int first, int count, Span<ushort> destination)
    {
        if (_bits is null || !_slices.TryGetValue(name, out var slice))
        {
            return _bits is not null && _bits.ReadBFloat16Rows(name, first, count, destination);
        }

        int columns = Check(slice, first, count);
        for (int done = 0; done < count;)
        {
            var (stored, at, rows) = Run(slice, first + done, count - done);
            if (!_bits.ReadBFloat16Values(stored, at * columns, destination.Slice(done * columns, rows * columns)))
            {
                return done == 0 ? false : throw Partly(slice);
            }

            done += rows;
        }

        return true;
    }

    /// <inheritdoc />
    public bool ReadBFloat16Values(string name, long first, Span<ushort> destination)
    {
        if (_bits is null || !_slices.TryGetValue(name, out var slice))
        {
            return _bits is not null && _bits.ReadBFloat16Values(name, first, destination);
        }

        int columns = slice.Shape[1];
        return columns > 0 && first % columns == 0 && destination.Length % columns == 0
            && ReadBFloat16Rows(name, checked((int)(first / columns)), destination.Length / columns, destination);
    }

    /// <inheritdoc />
    /// <remarks>A slice of several tensors has a type when all store it, with no scales; else it is read as float32 values.</remarks>
    public ElementType? StoredTypeOf(string name) => _slices.TryGetValue(name, out var slice) ? TypeOf(slice) : _typed?.StoredTypeOf(name);

    private ElementType? TypeOf(TensorSlice slice)
    {
        var type = _typed?.SlicedTypeOf(slice.Stored);
        if (type is null || slice.Next is null)
        {
            return type;
        }

        for (var part = slice; part is not null; part = part.Next)
        {
            if (_typed!.SlicedTypeOf(part.Stored) is not { } stored || !WeightEncoding.Same(stored, type) || _typed.ScalingOf(part.Stored) is not null)
            {
                return null;
            }
        }

        return type;
    }

    /// <inheritdoc />
    public ElementType? SlicedTypeOf(string name) => _slices.ContainsKey(name) ? StoredTypeOf(name) : _typed?.SlicedTypeOf(name);

    /// <inheritdoc />
    public ElementType? BlockTypeOf(string name) => _slices.ContainsKey(name) ? ScalingOf(name) is null ? StoredTypeOf(name) : null : _typed?.BlockTypeOf(name);

    /// <inheritdoc />
    public bool ReadStored(string name, Span<byte> destination) =>
        _slices.TryGetValue(name, out var slice) ? ReadStoredRows(name, 0, slice.Shape[0], destination) : _typed is not null && _typed.ReadStored(name, destination);

    /// <inheritdoc />
    public bool ReadStoredRows(string name, int first, int count, Span<byte> destination)
    {
        if (_typed is null || !_slices.TryGetValue(name, out var slice))
        {
            return _typed is not null && _typed.ReadStoredRows(name, first, count, destination);
        }

        int columns = Check(slice, first, count);
        if (TypeOf(slice) is not { } type || type.ByteCount(columns) is var rowBytes && destination.Length != count * rowBytes)
        {
            return false;
        }

        for (int done = 0; done < count;)
        {
            var (stored, at, rows) = Run(slice, first + done, count - done);
            if (!_typed.ReadStoredValues(stored, at * columns, destination.Slice(checked((int)(done * rowBytes)), checked((int)(rows * rowBytes)))))
            {
                return done == 0 ? false : throw Partly(slice);
            }

            done += rows;
        }

        return true;
    }

    /// <inheritdoc />
    public bool ReadStoredValues(string name, long first, Span<byte> destination)
    {
        if (_typed is null || !_slices.TryGetValue(name, out var slice))
        {
            return _typed is not null && _typed.ReadStoredValues(name, first, destination);
        }

        int columns = slice.Shape[1];
        return StoredTypeOf(name) is { } type && first % columns == 0 && type.ByteCount(columns) is var rowBytes && destination.Length % rowBytes == 0
            && ReadStoredRows(name, checked((int)(first / columns)), checked((int)(destination.Length / rowBytes)), destination);
    }

    /// <inheritdoc />
    public Abstraction.Formats.StoredScaling? ScalingOf(string name) => _slices.TryGetValue(name, out var slice) ? slice.Next is null ? _typed?.SliceScalingOf(slice) : null : _typed?.ScalingOf(name);

    /// <inheritdoc />
    public Abstraction.Formats.StoredScaling? SliceScalingOf(TensorSlice slice)
    {
        ArgumentNullException.ThrowIfNull(slice);
        return !_slices.ContainsKey(slice.Stored) ? _typed?.SliceScalingOf(slice)
            : ScalingOf(slice.Stored) is null ? null : throw new NotSupportedException($"'{slice.Stored}' is a slice itself, stored with scales.");
    }

    /// <inheritdoc />
    /// <remarks>A slice of one run lies in one place; one of several is read into memory.</remarks>
    public StoredLocation? Locate(string name, out string? why)
    {
        if (_inner is not IMappedTensorStore mapped)
        {
            why = "the checkpoint's format is not read in place";
            return null;
        }

        if (!_slices.TryGetValue(name, out var slice))
        {
            return mapped.Locate(name, out why);
        }

        if (!slice.OneRun)
        {
            why = "its rows are apart in the file";
            return null;
        }

        if (mapped.Locate(slice.Stored, out why) is not { } whole)
        {
            return null;
        }

        long rowBytes = whole.Type.ByteCount(slice.Shape[1]);
        return whole with { Offset = whole.Offset + slice.First * rowBytes, Length = slice.Shape[0] * rowBytes };
    }

    /// <inheritdoc />
    public TimeSpan? ReadTime => _inner.ReadTime;

    /// <inheritdoc />
    public long? BytesRead => _inner.BytesRead;

    /// <summary>Disposes the inner store when this store owns it.</summary>
    public void Dispose()
    {
        if (_ownsInner)
        {
            _inner.Dispose();
        }
    }

    // The slice's values, from a store that reads the whole tensor only too.
    private void ReadWhole(TensorSlice slice, Span<float> destination)
    {
        int rows = slice.Shape[0], columns = slice.Shape[1];
        if (rows == 0 || ReadRows(slice.Name, 0, rows, destination))
        {
            return;
        }

        int done = 0;
        for (var part = slice; part is not null; part = part.Next)
        {
            var whole = _inner.Read(part.Stored);
            for (int row = 0; row < part.OwnRows; row++, done++)
            {
                whole.AsSpan(checked((int)(part.RowOf(row) * columns)), columns).CopyTo(destination[(done * columns)..]);
            }
        }
    }

    // The stored row the slice's row `row` is and the tensor it is in, and how many of the `left` rows from it follow one another
    // in the file.
    private static (string Stored, long At, int Rows) Run(TensorSlice slice, int row, int left)
    {
        var part = slice;
        while (row >= part.OwnRows && part.Next is { } next)
        {
            row -= part.OwnRows;
            part = next;
        }

        left = Math.Min(left, part.OwnRows - row);
        return (part.Stored, part.RowOf(row), part.OwnOneRun ? left : Math.Min(left, part.Run - row % part.Run));
    }

    private static int Check(TensorSlice slice, int first, int count)
    {
        if (first < 0 || count < 0 || first > slice.Shape[0] - count)
        {
            throw new ArgumentOutOfRangeException(nameof(count), $"Rows [{first}, {first + (long)count}) of '{slice.Name}' [{string.Join(", ", slice.Shape)}].");
        }

        return slice.Shape[1];
    }

    private static InvalidDataException Partly(TensorSlice slice) => new($"'{slice.Name}' ({slice.Describe()} of '{slice.Stored}') could be read in part only.");
}
