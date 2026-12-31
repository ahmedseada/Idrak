// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;

namespace Idrak.Layers;

/// <summary>
/// What the blocks of one pass over [batch, steps, features] share: how long each sequence is, and what the blocks read of
/// that, each made once a pass and not once a block. The key ranges and the rows' mask are made with it and belong to the
/// <see cref="TensorScope"/> it is made in; the masks a composed attention asks for (<see cref="Mask"/>) are kept until
/// <see cref="Dispose"/>, so a block recomputed in the backward pass reads the same ones.
/// </summary>
public sealed class SequenceBatch : IDisposable
{
    /// <summary>What a masked score has added: small enough that nothing of the key is left after the softmax, finite so a row of padding alone gives numbers.</summary>
    internal const float Masked = -1e4f;

    private readonly int[] _lengths;
    private readonly Device _device;
    private readonly Lock _gate = new();
    private List<((int FirstRow, int Rows, int FirstKey, int Keys, int Left, int Right) Key, Tensor Mask)>? _masks;

    /// <summary>
    /// A batch of <paramref name="batch"/> sequences of <paramref name="steps"/> steps on <paramref name="device"/>, of which
    /// sequence n has <paramref name="lengths"/>[n] (all of them when null); the steps after are padding.
    /// </summary>
    /// <exception cref="ArgumentException">Not one length, between 0 and <paramref name="steps"/>, for each sequence.</exception>
    public SequenceBatch(int batch, int steps, IReadOnlyList<int>? lengths, Device device)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(batch);
        ArgumentOutOfRangeException.ThrowIfNegative(steps);
        ArgumentNullException.ThrowIfNull(device);
        if (lengths is not null && lengths.Count != batch)
        {
            throw new ArgumentException($"{lengths.Count} lengths for {batch} sequences.", nameof(lengths));
        }

        (Batch, Steps, _device) = (batch, steps, device);
        _lengths = new int[batch];
        Full = true;
        for (int i = 0; i < batch; i++)
        {
            int length = lengths?[i] ?? steps;
            if ((uint)length > (uint)steps)
            {
                throw new ArgumentException($"Sequence {i} has {length} steps; the batch holds {steps}.", nameof(lengths));
            }

            _lengths[i] = length;
            Full &= length == steps;
        }

        int tables = Full ? 1 : batch;
        var starts = new float[tables * steps];
        var ends = new float[tables * steps];
        for (int i = 0; i < tables; i++)
        {
            ends.AsSpan(i * steps, steps).Fill(Full ? steps : _lengths[i]);
        }

        Starts = Tensor.From(starts, [starts.Length], device);
        Ends = Tensor.From(ends, [ends.Length], device);
        Rows = Full ? null : RowMask(_lengths, steps, device);
    }

    /// <summary>The sequences.</summary>
    public int Batch { get; }

    /// <summary>The steps each is padded to.</summary>
    public int Steps { get; }

    /// <summary>Each sequence's own steps.</summary>
    public IReadOnlyList<int> Lengths => _lengths;

    /// <summary>Whether no sequence is padded.</summary>
    public bool Full { get; }

    /// <summary>Each query's first key, as <see cref="Tensor.AttentionSpans"/> takes them: one table of [steps] when <see cref="Full"/>, else one a sequence, one after another.</summary>
    public Tensor Starts { get; }

    /// <summary>Each query's end (exclusive), laid out as <see cref="Starts"/>: its sequence's length.</summary>
    public Tensor Ends { get; }

    /// <summary>1 on each sequence's own steps and 0 on its padding, [batch · steps]; null when <see cref="Full"/>.</summary>
    public Tensor? Rows { get; }

    /// <summary>x [batch, steps, features] with its padding set to zero (as it is when <see cref="Full"/>).</summary>
    public Tensor Keep(Tensor x)
    {
        ArgumentNullException.ThrowIfNull(x);
        return Rows is null ? x : x.GroupAffine(Rows, null, Batch * Steps, x.Shape[^1]);
    }

    /// <summary>Whether this describes an input of <paramref name="batch"/> sequences of <paramref name="steps"/> steps.</summary>
    public bool Matches(int batch, int steps) => Batch == batch && Steps == steps;

    /// <summary>1 on the first <paramref name="lengths"/>[n] of <paramref name="steps"/> steps of each sequence n, 0 after them: [sequences · steps].</summary>
    public static Tensor RowMask(ReadOnlySpan<int> lengths, int steps, Device device)
    {
        var keep = new float[lengths.Length * steps];
        for (int i = 0; i < lengths.Length; i++)
        {
            keep.AsSpan(i * steps, lengths[i]).Fill(1f);
        }

        return Tensor.From(keep, [keep.Length], device);
    }

    /// <summary>
    /// What to add to the scores of the queries [<paramref name="firstRow"/>, + <paramref name="rows"/>) over the keys
    /// [<paramref name="firstKey"/>, + <paramref name="keys"/>): 0 where a query sees the key, a large negative number at padding
    /// and at keys more than <paramref name="left"/> steps before or <paramref name="right"/> steps after it (null: any
    /// distance). [rows, keys] when <see cref="Full"/>, else [batch · rows, keys]; null when nothing is masked.
    /// <paramref name="keep"/> keeps it for the pass's other blocks; else it belongs to the current scope.
    /// </summary>
    public Tensor? Mask(int firstRow, int rows, int firstKey, int keys, int? left, int? right, bool keep = true)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rows);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(keys);
        // The furthest a query of the piece looks back and ahead: a limit no query reaches masks nothing.
        int back = firstRow + rows - 1 - firstKey, ahead = firstKey + keys - 1 - firstRow;
        int l = left is { } a && a < back ? a : int.MaxValue, r = right is { } b && b < ahead ? b : int.MaxValue;
        bool band = l != int.MaxValue || r != int.MaxValue;
        if (Full && !band)
        {
            return null;
        }

        // Without padding only the distance between the first query and the first key matters: the pieces of a long sequence share one.
        var key = Full ? (0, rows, firstKey - firstRow, keys, l, r) : (firstRow, rows, firstKey, keys, l, r);
        if (!keep)
        {
            return Make(key.Item1, rows, key.Item3, keys, l, r);
        }

        lock (_gate)
        {
            _masks ??= [];
            foreach (var (known, mask) in _masks)
            {
                if (known == key)
                {
                    return mask;
                }
            }

            var made = TensorScope.Untrack(Make(key.Item1, rows, key.Item3, keys, l, r));
            _masks.Add((key, made));
            return made;
        }
    }

    private Tensor Make(int firstRow, int rows, int firstKey, int keys, int left, int right)
    {
        int tables = Full ? 1 : Batch, size = checked(tables * rows * keys);
        float[] rented = ArrayPool<float>.Shared.Rent(size);
        try
        {
            var values = rented.AsSpan(0, size);
            values.Clear();
            for (int n = 0; n < tables; n++)
            {
                int length = Full ? int.MaxValue : _lengths[n] - firstKey;                       // the first key that is padding, from firstKey
                for (int i = 0; i < rows; i++)
                {
                    var row = values.Slice((n * rows + i) * keys, keys);
                    long own = (long)firstRow + i - firstKey;                                    // the query's own column
                    int from = left == int.MaxValue ? 0 : (int)Math.Clamp(own - left, 0, keys);
                    int to = right == int.MaxValue ? keys : (int)Math.Clamp(own + right + 1, 0, keys);
                    to = Math.Clamp(Math.Min(to, length), from, keys);
                    row[..from].Fill(Masked);
                    row[to..].Fill(Masked);
                }
            }

            return Tensor.From(values, [tables * rows, keys], _device);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(rented);
        }
    }

    /// <summary>Releases the kept masks: once the pass, and its backward pass when it is trained, have read them.</summary>
    public void Dispose()
    {
        lock (_gate)
        {
            _masks?.ForEach(m => m.Mask.Dispose());
            _masks = null;
        }
    }
}
