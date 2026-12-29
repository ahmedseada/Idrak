// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;

namespace Idrak.Abstraction.Retrieval;

/// <summary>
/// An <see cref="IVectorStore"/> held in memory: exact search (every record is compared, SIMD dot products), records
/// replaced or removed by id, metadata filters. Thread-safe. For collections that fit in memory; implement
/// <see cref="IVectorStore"/> over a vector database for larger ones.
/// </summary>
public sealed class InMemoryVectorStore : IVectorStore
{
    private readonly Lock _gate = new();
    private readonly Dictionary<string, int> _slots = [];                  // id → slot
    private readonly List<VectorRecord?> _records = [];                     // null: a removed record's free slot
    private readonly StoredVectors? _format;
    private readonly List<byte[]?> _stored = [];                            // the slots' vectors in _format's type (the records then hold none)
    private readonly Stack<int> _free = [];

    /// <summary>Creates an empty store for vectors of <paramref name="dimensions"/> values.</summary>
    /// <param name="dimensions">The length of every vector.</param>
    /// <param name="metric">Dot product (vectors already unit length) or cosine (vectors scaled to unit length when stored and searched).</param>
    /// <param name="type">What the vectors are held in, any element type that can be read and written (<see cref="TypeUses.For"/>); null: float32.</param>
    /// <exception cref="NotSupportedException">The type cannot be read or written: the message names it and the missing part.</exception>
    public InMemoryVectorStore(int dimensions, VectorMetric metric = VectorMetric.Cosine, ElementType? type = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(dimensions);
        Dimensions = dimensions;
        Metric = metric;
        _format = StoredVectors.For(type, dimensions);
    }

    /// <summary>What the vectors are held in (a plain integer type in its scaled form).</summary>
    public ElementType Type => _format?.Type ?? ElementType.Float32;

    /// <summary>The length of every vector.</summary>
    public int Dimensions { get; }

    /// <summary>How vectors are compared.</summary>
    public VectorMetric Metric { get; }

    /// <summary>The number of records.</summary>
    public int Count
    {
        get
        {
            lock (_gate)
            {
                return _slots.Count;
            }
        }
    }

    /// <inheritdoc />
    public ValueTask UpsertAsync(IReadOnlyList<VectorRecord> records, CancellationToken cancellationToken = default)
    {
        lock (_gate)
        {
            foreach (var record in records)
            {
                if (record.Vector.Length != Dimensions)
                {
                    throw new ArgumentException($"Record '{record.Id}' has {record.Vector.Length} values; the store holds {Dimensions}.", nameof(records));
                }

                var stored = record with { Vector = Metric == VectorMetric.Cosine ? Unit(record.Vector) : [.. record.Vector] };
                byte[]? bytes = null;
                if (_format is { } format)
                {
                    bytes = format.Encode(stored.Vector);
                    stored = stored with { Vector = [] };
                }

                if (_slots.TryGetValue(record.Id, out int slot))
                {
                    _records[slot] = stored;
                }
                else if (_free.TryPop(out slot))
                {
                    _records[slot] = stored;
                    _slots[record.Id] = slot;
                }
                else
                {
                    slot = _records.Count;
                    _slots[record.Id] = slot;
                    _records.Add(stored);
                    _stored.Add(null);
                }

                _stored[slot] = bytes;
            }
        }

        return ValueTask.CompletedTask;
    }

    /// <inheritdoc />
    public ValueTask<IReadOnlyList<VectorMatch>> SearchAsync(float[] query, int top, IReadOnlyDictionary<string, string>? where = null,
        CancellationToken cancellationToken = default)
    {
        if (query.Length != Dimensions)
        {
            throw new ArgumentException($"Expected {Dimensions} values, got {query.Length}.", nameof(query));
        }

        var q = Metric == VectorMetric.Cosine ? Unit(query) : query;
        lock (_gate)
        {
            // The best hits kept in a heap over slots (ties to the earlier slot), then read back as ids.
            var best = new TopHits(top);
            var widened = _format is null ? [] : new float[_format.Values];
            for (int slot = 0; slot < _records.Count; slot++)
            {
                if (_records[slot] is { } record && Matches(record.Metadata, where))
                {
                    if (_format is { } format)
                    {
                        format.Type.Decode(_stored[slot], widened);
                        best.Offer(slot, Dot(q, widened.AsSpan(0, Dimensions)));
                    }
                    else
                    {
                        best.Offer(slot, Dot(q, record.Vector));
                    }
                }
            }

            IReadOnlyList<VectorMatch> matches = [.. best.ToArray().Select(h => new VectorMatch(_records[h.Id]!.Id, h.Score, _records[h.Id]!.Metadata))];
            return ValueTask.FromResult(matches);
        }
    }

    /// <inheritdoc />
    public ValueTask DeleteAsync(IReadOnlyList<string> ids, CancellationToken cancellationToken = default)
    {
        lock (_gate)
        {
            foreach (var id in ids)
            {
                if (_slots.Remove(id, out int slot))
                {
                    _records[slot] = null;
                    _stored[slot] = null;
                    _free.Push(slot);
                }
            }
        }

        return ValueTask.CompletedTask;
    }

    private static bool Matches(IReadOnlyDictionary<string, string>? metadata, IReadOnlyDictionary<string, string>? where)
    {
        if (where is null || where.Count == 0)
        {
            return true;
        }

        if (metadata is null)
        {
            return false;
        }

        foreach (var (key, value) in where)
        {
            if (!metadata.TryGetValue(key, out var actual) || actual != value)
            {
                return false;
            }
        }

        return true;
    }

    private static float[] Unit(float[] vector)
    {
        double norm = Math.Sqrt(Dot(vector, vector));
        return norm > 0 ? [.. vector.Select(v => (float)(v / norm))] : [.. vector];
    }

    // SIMD lanes of the machine's width when the hardware runs them, then a scalar tail (all scalar without SIMD).
    private static double Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        int i = 0;
        float total = 0;
        if (Vector.IsHardwareAccelerated && a.Length >= Vector<float>.Count)
        {
            var sum = Vector<float>.Zero;
            for (; i <= a.Length - Vector<float>.Count; i += Vector<float>.Count)
            {
                sum += new Vector<float>(a[i..]) * new Vector<float>(b[i..]);
            }

            total = Vector.Sum(sum);
        }

        for (; i < a.Length; i++)
        {
            total += a[i] * b[i];
        }

        return total;
    }
}
