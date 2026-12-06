// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Models;

/// <summary>
/// A stored tensor's values read one at a time where the host computes from them (a weight norm folded at load, a vocoder's
/// standardization): its bytes as its type stores them, each value made float32 by its type as it is read, the value its
/// type's own read gives; never all widened at once. For a type whose blocks are one value each (a float16, bfloat16,
/// float8 or integer checkpoint's).
/// </summary>
public readonly struct StoredValues
{
    private readonly IElementType _type;
    private readonly byte[] _bytes;
    private readonly int _size;

    /// <summary>The values of <paramref name="type"/> stored as <paramref name="bytes"/> (the tensor <paramref name="name"/>'s).</summary>
    /// <exception cref="NotSupportedException">The type's blocks hold more than one value.</exception>
    public StoredValues(IElementType type, byte[] bytes, string name)
    {
        ArgumentNullException.ThrowIfNull(type);
        ArgumentNullException.ThrowIfNull(bytes);
        long size = type.ByteCount(1);
        if (type.Description.UnitValues != 1 || size <= 0 || type.ByteCount(2) != 2 * size)
        {
            throw new NotSupportedException($"'{name}' is stored as {type.Name}, whose blocks hold {type.Description.UnitValues} values: its values are read a value at a time from types of one value a block.");
        }

        (_type, _bytes, _size) = (type, bytes, (int)size);
        Count = bytes.Length / _size;
    }

    /// <summary>The values held.</summary>
    public int Count { get; }

    /// <summary>Value <paramref name="index"/>, made float32 by its type as it is read.</summary>
    public float this[int index]
    {
        get
        {
            float value = 0f;
            _type.Read(_bytes.AsSpan(checked(index * _size), _size), System.Runtime.InteropServices.MemoryMarshal.CreateSpan(ref value, 1));
            return value;
        }
    }
}
