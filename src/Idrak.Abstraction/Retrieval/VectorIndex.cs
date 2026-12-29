// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Buffers.Binary;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Text;

namespace Idrak.Abstraction.Retrieval;

/// <summary>How a <see cref="VectorIndex"/> compares vectors.</summary>
public enum VectorMetric
{
    /// <summary>Dot product (use for vectors that are already unit length, like those of a text encoder such as Idrak.Text's <c>TextEncoder</c>).</summary>
    Dot,

    /// <summary>Cosine similarity: vectors are scaled to unit length when added and when searched.</summary>
    Cosine,
}

/// <summary>
/// Exact nearest-neighbour search over stored vectors (every vector is compared, with SIMD). Fast enough for tens of
/// thousands of chunks on one thread and millions in batches; ids are the order of addition. The vectors are held as
/// float32, or in any element type that can be read and written, which takes less memory and rounds the scores.
/// </summary>
public sealed class VectorIndex
{
    private const uint Magic = 0x3156_4B49; // "IKV1"
    private const uint TypedMagic = 0x3256_4B49; // "IKV2": the vectors in an element type, named in the header
    private readonly List<float> _data = [];                                // float32 vectors
    private readonly StoredVectors? _format;
    private readonly List<byte> _stored = [];                               // or vectors in _format's type

    /// <summary>Creates an empty index for vectors of <paramref name="dimensions"/> values compared with <paramref name="metric"/>.</summary>
    /// <param name="dimensions">The length of every vector.</param>
    /// <param name="metric">How vectors are compared.</param>
    /// <param name="type">What the vectors are held in (<see cref="TypeUses.For"/>); null: float32.</param>
    /// <exception cref="NotSupportedException">The type cannot be read or written: the message names it and the missing part.</exception>
    public VectorIndex(int dimensions, VectorMetric metric, ElementType? type = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(dimensions);
        Dimensions = dimensions;
        Metric = metric;
        _format = StoredVectors.For(type, dimensions);
    }

    /// <summary>What the vectors are held in (a plain integer type in its scaled form).</summary>
    public ElementType Type => _format?.Type ?? ElementType.Float32;

    /// <summary>The bytes the vectors take.</summary>
    public long VectorBytes => _format is null ? 4L * _data.Count : _stored.Count;

    /// <summary>Values per vector.</summary>
    public int Dimensions { get; }

    /// <summary>The comparison.</summary>
    public VectorMetric Metric { get; }

    /// <summary>Number of vectors.</summary>
    public int Count => _format is { } format ? _stored.Count / format.Bytes : _data.Count / Dimensions;

    /// <summary>Adds a vector and returns its id.</summary>
    public int Add(ReadOnlySpan<float> vector)
    {
        if (vector.Length != Dimensions)
        {
            throw new ArgumentException($"Expected {Dimensions} values, got {vector.Length}.", nameof(vector));
        }

        int id = Count;
        var copy = vector.ToArray();
        if (Metric == VectorMetric.Cosine)
        {
            Normalize(copy);
        }

        if (_format is { } format)
        {
            int at = _stored.Count;
            CollectionsMarshal.SetCount(_stored, checked(at + format.Bytes));
            format.Encode(copy, CollectionsMarshal.AsSpan(_stored).Slice(at, format.Bytes));
        }
        else
        {
            _data.AddRange(copy);
        }

        return id;
    }

    /// <summary>Adds several vectors.</summary>
    public void AddRange(IEnumerable<float[]> vectors)
    {
        foreach (var v in vectors)
        {
            Add(v);
        }
    }

    /// <summary>The <paramref name="top"/> most similar vectors to <paramref name="query"/>, best first (ties by id).</summary>
    public IReadOnlyList<SearchHit> Search(ReadOnlySpan<float> query, int top)
    {
        if (query.Length != Dimensions)
        {
            throw new ArgumentException($"Expected {Dimensions} values, got {query.Length}.", nameof(query));
        }

        var q = query.ToArray();
        if (Metric == VectorMetric.Cosine)
        {
            Normalize(q);
        }

        int keep = Math.Min(top, Count);
        if (keep <= 0)
        {
            return [];
        }

        var best = new TopHits(keep);
        if (_format is { } format)
        {
            SearchStored(q, format, best);
            return best.ToArray();
        }

        var data = CollectionsMarshal.AsSpan(_data);
        for (int i = 0; i < Count; i++)
        {
            best.Offer(i, Dot(q, data.Slice(i * Dimensions, Dimensions)));
        }

        return best.ToArray();
    }

    // A few stored vectors widened at a time into one buffer.
    private void SearchStored(float[] query, StoredVectors format, TopHits best)
    {
        var stored = CollectionsMarshal.AsSpan(_stored);
        int count = Count;
        var rented = ArrayPool<float>.Shared.Rent(checked(Math.Min(format.Rows, count) * format.Values));
        try
        {
            for (int start = 0; start < count; start += format.Rows)
            {
                int rows = Math.Min(format.Rows, count - start);
                format.Type.Decode(stored.Slice(start * format.Bytes, rows * format.Bytes), rented.AsSpan(0, rows * format.Values));
                for (int r = 0; r < rows; r++)
                {
                    best.Offer(start + r, Dot(query, rented.AsSpan(r * format.Values, Dimensions)));
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(rented);
        }
    }

    /// <summary>The stored vector with id <paramref name="id"/>, widened to float32.</summary>
    public float[] this[int id] => _format is { } format ? format.Decode(CollectionsMarshal.AsSpan(_stored).Slice(id * format.Bytes, format.Bytes))
        : CollectionsMarshal.AsSpan(_data).Slice(id * Dimensions, Dimensions).ToArray();

    /// <summary>Writes the index (dimensions, metric and vectors) to <paramref name="stream"/>; the stream stays open.</summary>
    public void Save(Stream stream)
    {
        using var writer = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true);
        if (_format is { } format)
        {
            writer.Write(TypedMagic);
            writer.Write(Dimensions);
            writer.Write((int)Metric);
            writer.Write(Count);
            writer.Write(format.Type.Name);
            writer.Write(format.Bytes);                                     // what a type of that name must take when read
            writer.Write(CollectionsMarshal.AsSpan(_stored));
            return;
        }

        writer.Write(Magic);
        writer.Write(Dimensions);
        writer.Write((int)Metric);
        writer.Write(Count);
        if (BitConverter.IsLittleEndian)
        {
            writer.Write(MemoryMarshal.AsBytes(CollectionsMarshal.AsSpan(_data)));    // the file's byte order: no copy
            return;
        }

        var data = _data.ToArray();
        var bits = MemoryMarshal.Cast<float, int>(data.AsSpan());
        BinaryPrimitives.ReverseEndianness(bits, bits);
        writer.Write(MemoryMarshal.AsBytes(data.AsSpan()));
    }

    /// <summary>Reads an index written by <see cref="Save"/> (its vectors in the type it was saved with, which must be registered).</summary>
    public static VectorIndex Load(Stream stream)
    {
        using var reader = new BinaryReader(stream, Encoding.UTF8, leaveOpen: true);
        uint magic = reader.ReadUInt32();
        if (magic == TypedMagic)
        {
            int dimensions = reader.ReadInt32();
            var metric = (VectorMetric)reader.ReadInt32();
            int count = reader.ReadInt32();
            string type = reader.ReadString();
            int bytes = reader.ReadInt32();
            var typed = new VectorIndex(dimensions, metric, ElementTypes.Get(type));
            if (typed._format is not { } format || format.Bytes != bytes || count < 0)
            {
                throw new InvalidDataException($"The vector index holds {count} vectors of {bytes} bytes each in the element type {type}; the type registered as {type} takes {typed._format?.Bytes ?? dimensions * 4}.");
            }

            CollectionsMarshal.SetCount(typed._stored, checked(count * bytes));
            reader.BaseStream.ReadExactly(CollectionsMarshal.AsSpan(typed._stored));
            return typed;
        }

        if (magic != Magic)
        {
            throw new InvalidDataException("Not a Idrak vector index.");
        }

        var index = new VectorIndex(reader.ReadInt32(), (VectorMetric)reader.ReadInt32());
        int length = reader.ReadInt32() * index.Dimensions;
        CollectionsMarshal.SetCount(index._data, length);                     // read straight into the index's list
        var data = CollectionsMarshal.AsSpan(index._data);
        reader.BaseStream.ReadExactly(MemoryMarshal.AsBytes(data));
        if (!BitConverter.IsLittleEndian)
        {
            var bits = MemoryMarshal.Cast<float, int>(data);
            BinaryPrimitives.ReverseEndianness(bits, bits);
        }

        return index;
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

    private static void Normalize(Span<float> v)
    {
        double norm = Math.Sqrt(Dot(v, v));
        if (norm > 0)
        {
            for (int i = 0; i < v.Length; i++)
            {
                v[i] = (float)(v[i] / norm);
            }
        }
    }
}
