// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;

namespace Idrak.Abstraction.Retrieval;

/// <summary>
/// How a vector index or store holds vectors in an element type: each vector whole blocks of the type (its last block filled
/// up with zeros), a plain integer type in its scaled form (<see cref="ScaledTypes"/>), widened a few at a time to compare.
/// </summary>
internal sealed class StoredVectors
{
    // The float32 values widened at once by a scan: what a core's first two caches hold beside the rows read.
    private const int ScanValues = 1 << 14;

    public StoredVectors(ElementType type, int dimensions)
    {
        Type = TypeUses.For(type, "vectors");
        Dimensions = dimensions;
        Values = Type.RowValues(dimensions);
        Bytes = checked((int)Type.ByteCount(Values));
        Rows = Math.Max(1, ScanValues / Values);
    }

    public ElementType Type { get; }

    public int Dimensions { get; }

    /// <summary>A stored vector's values, its padding included.</summary>
    public int Values { get; }

    /// <summary>A stored vector's bytes.</summary>
    public int Bytes { get; }

    /// <summary>The vectors a scan widens at once.</summary>
    public int Rows { get; }

    /// <summary>The type a caller asks for, or null for float32 (kept as it is).</summary>
    public static StoredVectors? For(ElementType? type, int dimensions) => type is null || ReferenceEquals(type, ElementType.Float32) ? null : new(type, dimensions);

    public void Encode(ReadOnlySpan<float> vector, Span<byte> row)
    {
        if (Values == Dimensions)
        {
            Type.Encode(vector, row);
            return;
        }

        var whole = ArrayPool<float>.Shared.Rent(Values);
        try
        {
            var padded = whole.AsSpan(0, Values);
            vector.CopyTo(padded);
            padded[vector.Length..].Clear();
            Type.Encode(padded, row);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(whole);
        }
    }

    public byte[] Encode(ReadOnlySpan<float> vector)
    {
        var row = new byte[Bytes];
        Encode(vector, row);
        return row;
    }

    public float[] Decode(ReadOnlySpan<byte> row)
    {
        var whole = new float[Values];
        Type.Decode(row, whole);
        return Values == Dimensions ? whole : whole[..Dimensions];
    }
}
