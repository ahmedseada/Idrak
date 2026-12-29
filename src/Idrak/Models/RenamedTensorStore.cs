// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Models;

/// <summary>
/// Another store's tensors under the names a reader asks for (family-neutral: a vision part's names without its
/// checkpoint's prefix, one model's layer names read from another's checkpoint), and, when asked to, a weight stored
/// weight-normed read folded: a <c>….weight</c> the store lacks, held as gains and directions (PyTorch's
/// <c>weight_g</c> and <c>weight_v</c>, or <c>parametrizations.weight.original0</c> and <c>original1</c>), reads as
/// <see cref="StoredWeights.FoldWeightNorm(ReadOnlySpan{float}, Span{float})"/> folds them. A tensor read under its stored name keeps everything the store
/// gives (its format, bfloat16 copies, transposed reads, read time and bytes); nothing is read until asked for.
/// </summary>
/// <example>
/// <code>
/// // Only the vision tower's tensors, without the "vision_tower." prefix:
/// var vision = new RenamedTensorStore(checkpoint, names.ToDictionary(n => n["vision_tower.".Length..], n => n));
/// // Every name through a function, weight-normed weights folded, the checkpoint left open:
/// var renamed = new RenamedTensorStore(checkpoint, name => name.Replace("decoder.", "dec."), foldWeightNorm: true, ownsInner: false);
/// </code>
/// </example>
public sealed class RenamedTensorStore : IBFloat16TensorStore
{
    private const string Weight = ".weight";
    private readonly ITensorStore _inner;
    private readonly IReadOnlyDictionary<string, string>? _names;
    private readonly Func<string, string>? _rename;
    private readonly bool _foldWeightNorm;
    private readonly bool _ownsInner;

    /// <summary>
    /// Shows the tensors <paramref name="names"/> lists (shown name → stored name) and only those.
    /// </summary>
    /// <param name="inner">The store the tensors are read from.</param>
    /// <param name="names">Each shown name with its name in <paramref name="inner"/>.</param>
    /// <param name="foldWeightNorm">Whether a <c>….weight</c> stored weight-normed reads folded.</param>
    /// <param name="ownsInner">Whether disposing this store disposes <paramref name="inner"/>.</param>
    public RenamedTensorStore(ITensorStore inner, IReadOnlyDictionary<string, string> names, bool foldWeightNorm = false, bool ownsInner = true)
    {
        ArgumentNullException.ThrowIfNull(inner);
        ArgumentNullException.ThrowIfNull(names);
        (_inner, _names, _foldWeightNorm, _ownsInner) = (inner, names, foldWeightNorm, ownsInner);
    }

    /// <summary>
    /// Shows every name through <paramref name="rename"/> (shown name → stored name; a name it leaves as it is passes
    /// through). <see cref="Names"/> are then the inner store's, since a function cannot be listed.
    /// </summary>
    /// <param name="inner">The store the tensors are read from.</param>
    /// <param name="rename">The stored name of a shown name.</param>
    /// <param name="foldWeightNorm">Whether a <c>….weight</c> stored weight-normed reads folded.</param>
    /// <param name="ownsInner">Whether disposing this store disposes <paramref name="inner"/>.</param>
    public RenamedTensorStore(ITensorStore inner, Func<string, string> rename, bool foldWeightNorm = false, bool ownsInner = true)
    {
        ArgumentNullException.ThrowIfNull(inner);
        ArgumentNullException.ThrowIfNull(rename);
        (_inner, _rename, _foldWeightNorm, _ownsInner) = (inner, rename, foldWeightNorm, ownsInner);
    }

    /// <summary>The store the tensors are read from.</summary>
    public ITensorStore Inner => _inner;

    /// <inheritdoc />
    public IEnumerable<string> Names => _names?.Keys ?? _inner.Names;

    /// <inheritdoc />
    public bool Contains(string name)
    {
        if (_names is not null)
        {
            return _names.ContainsKey(name);
        }

        string stored = _rename!(name);
        return _inner.Contains(stored) || Folded(name, stored) is not null;
    }

    /// <inheritdoc />
    public int[] ShapeOf(string name) => Resolve(name) switch
    {
        (_, { } norm) => _inner.ShapeOf(norm.Directions),
        var (stored, _) => _inner.ShapeOf(stored),
    };

    /// <inheritdoc />
    public float[] Read(string name)
    {
        var (stored, norm) = Resolve(name);
        if (norm is not { } folded)
        {
            return _inner.Read(stored);
        }

        var values = new float[_inner.ShapeOf(folded.Directions).Aggregate(1, (n, d) => checked(n * d))];
        ReadInto(name, transposed: false, values);                         // an array of our own: the store may give the one it keeps
        return values;
    }

    // A folded weight's gains, one per row of its directions.
    private float[] Gains(string gains, string directions)
    {
        var values = _inner.Read(gains);
        int rows = _inner.ShapeOf(directions) is [var first, ..] ? first : 1;
        return values.Length == rows ? values : throw new InvalidDataException($"The weight norm '{gains}' holds {values.Length} values for the {rows} filters of '{directions}'.");
    }

    /// <inheritdoc />
    /// <remarks>Two stored tensors are compared by the inner store (piece by piece where it can); a folded weight is computed first.</remarks>
    public bool SameValues(string first, string second) =>
        Resolve(first) is (var a, null) && Resolve(second) is (var b, null) ? _inner.SameValues(a, b)
        : ShapeOf(first).AsSpan().SequenceEqual(ShapeOf(second)) && Read(first).AsSpan().SequenceEqual(Read(second));

    /// <inheritdoc />
    public float[] ReadTransposed(string name)
    {
        var (stored, norm) = Resolve(name);
        if (norm is null)
        {
            return _inner.ReadTransposed(stored);
        }

        var values = new float[ShapeOf(name).Aggregate(1, (n, d) => checked(n * d))];
        ReadInto(name, transposed: true, values);
        return values;
    }

    /// <inheritdoc />
    public void ReadInto(string name, bool transposed, Span<float> destination)
    {
        if (Resolve(name) is (var stored, null))
        {
            _inner.ReadInto(stored, transposed, destination);
            return;
        }

        // A folded weight: its directions read into place, then folded there; transposed, a piece of rows at a time (a row's
        // norm takes the whole row, which the transpose has in a column).
        var (_, norm) = Resolve(name);
        var shape = ShapeOf(name);
        long count = shape.Aggregate(1L, (n, d) => n * d);
        if (count != destination.Length)
        {
            throw new ArgumentException($"'{name}' has {count} values, the destination {destination.Length}.", nameof(destination));
        }

        if (!transposed)
        {
            _inner.ReadInto(norm!.Value.Directions, transposed: false, destination);
            StoredWeights.FoldWeightNorm(Gains(norm.Value.Gains, norm.Value.Directions), destination);
            return;
        }

        int rows = shape[0], columns = rows == 0 ? 0 : destination.Length / rows;
        if (count > 0 && !MatrixPieces.Fill(destination, columns, (outputs, first, n, piece) => outputs && ReadRows(name, first, n, piece)))
        {
            HostParallel.Transpose(Read(name), rows, columns).CopyTo(destination);   // a store that reads a tensor whole only
        }
    }

    /// <inheritdoc />
    public WeightFormat? FormatOf(string name) => Resolve(name) is (var stored, null) ? _inner.FormatOf(stored) : null;   // a folded weight is computed in float32

    /// <inheritdoc />
    public bool ReadBFloat16(string name, bool transposed, Span<ushort> destination, int stride) =>
        _inner is IBFloat16TensorStore inner && Resolve(name) is (var stored, null) && inner.ReadBFloat16(stored, transposed, destination, stride);

    /// <inheritdoc />
    public bool ReadBFloat16Rows(string name, int first, int count, Span<ushort> destination) =>
        _inner is IBFloat16TensorStore inner && Resolve(name) is (var stored, null) && inner.ReadBFloat16Rows(stored, first, count, destination);

    /// <inheritdoc />
    /// <remarks>A folded weight's too: a row's norm takes that row alone.</remarks>
    public bool ReadRows(string name, int first, int count, Span<float> destination)
    {
        var (stored, norm) = Resolve(name);
        if (norm is not { } folded)
        {
            return _inner.ReadRows(stored, first, count, destination);
        }

        var shape = _inner.ShapeOf(folded.Directions);
        if (shape.Length == 0 || !_inner.ReadRows(folded.Directions, first, count, destination))
        {
            return false;
        }

        int columns = shape.Skip(1).Aggregate(1, (n, d) => checked(n * d));
        StoredWeights.FoldWeightNorm(Gains(folded.Gains, folded.Directions).AsSpan(first, count), destination[..checked(count * columns)]);
        return true;
    }

    /// <inheritdoc />
    public bool ReadRows(string name, bool transposed, int first, int count, Span<float> destination) =>
        !transposed ? ReadRows(name, first, count, destination) : Resolve(name) is (var stored, null) && _inner.ReadRows(stored, transposed, first, count, destination);

    /// <inheritdoc />
    public bool ReadPart(string name, int axis, int first, int count, Span<float> destination) =>
        axis == 0 ? ReadRows(name, first, count, destination) : Resolve(name) is (var stored, null) && _inner.ReadPart(stored, axis, first, count, destination);

    /// <inheritdoc />
    public string? IdentityOf(string name) => Resolve(name) is (var stored, null) ? _inner.IdentityOf(stored) : null;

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

    // The stored name of a shown one.
    private string Stored(string name) =>
        _names is null ? _rename!(name)
        : _names.TryGetValue(name, out var stored) ? stored
        : throw new KeyNotFoundException($"No tensor '{name}' among the {_names.Count} this store shows.");

    // The stored name of a shown one, with the gains and directions to fold when it is a "….weight" the inner store lacks
    // but holds weight-normed. A name the function maps to nothing stored is refused here; one a map lists is left to the
    // inner store to refuse, as it would.
    private (string Stored, (string Gains, string Directions)? Norm) Resolve(string name)
    {
        string stored = Stored(name);
        if (_inner.Contains(stored))
        {
            return (stored, null);
        }

        var norm = Folded(name, stored);
        return norm is null && _names is null ? throw Missing(name, stored) : (stored, norm);
    }

    // The gains and directions of a "….weight" held weight-normed (when folding), else null.
    private (string Gains, string Directions)? Folded(string name, string stored) =>
        _foldWeightNorm && name.EndsWith(Weight, StringComparison.Ordinal) && stored.EndsWith(Weight, StringComparison.Ordinal)
            ? StoredWeights.WeightNormNames(_inner, stored[..^Weight.Length])
            : null;

    private static InvalidDataException Missing(string name, string stored) =>
        new($"The checkpoint has no tensor '{stored}' (read as '{name}').");
}
