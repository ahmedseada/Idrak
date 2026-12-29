// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Text;
using Idrak.Models;
using Idrak.Models.Abstractions;

namespace Idrak.Onnx;

/// <summary>Writes Protocol Buffers messages (the encoding of .onnx files): varints, fixed32 floats, length-delimited fields.</summary>
internal sealed class ProtoWriter
{
    private readonly MemoryStream _buffer = new();

    public long Length => _buffer.Length;

    public void WriteTo(Stream stream) => _buffer.WriteTo(stream);

    // The start of a field whose `length` bytes are written after it.
    public ProtoWriter Head(int field, long length)
    {
        Tag(field, 2);
        Varint((ulong)length);
        return this;
    }

    public ProtoWriter Int(int field, long value)
    {
        Tag(field, 0);
        Varint((ulong)value);
        return this;
    }

    public ProtoWriter Float(int field, float value)
    {
        Tag(field, 5);
        Span<byte> bytes = stackalloc byte[4];
        BinaryPrimitives.WriteSingleLittleEndian(bytes, value);
        _buffer.Write(bytes);
        return this;
    }

    public ProtoWriter String(int field, string value) => Bytes(field, Encoding.UTF8.GetBytes(value));

    public ProtoWriter Bytes(int field, ReadOnlySpan<byte> value)
    {
        Tag(field, 2);
        Varint((ulong)value.Length);
        _buffer.Write(value);
        return this;
    }

    public ProtoWriter Message(int field, ProtoWriter message) => Bytes(field, message._buffer.GetBuffer().AsSpan(0, (int)message._buffer.Length));

    public ProtoWriter PackedInts(int field, IEnumerable<long> values)
    {
        var packed = new ProtoWriter();
        foreach (long v in values)
        {
            packed.Varint((ulong)v);
        }

        return Message(field, packed);
    }

    public ProtoWriter PackedFloats(int field, IReadOnlyList<float> values)
    {
        var bytes = new byte[values.Count * 4];
        for (int i = 0; i < values.Count; i++)
        {
            BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(i * 4), values[i]);
        }

        return Bytes(field, bytes);
    }

    public byte[] ToArray() => _buffer.ToArray();

    private void Tag(int field, int wireType) => Varint((ulong)((field << 3) | wireType));

    private void Varint(ulong value)
    {
        while (value >= 0x80)
        {
            _buffer.WriteByte((byte)(value | 0x80));
            value >>= 7;
        }

        _buffer.WriteByte((byte)value);
    }
}

// A message too large to build in memory: what ProtoWriter wrote, in order, and the tensors whose values are read a piece at a
// time where they go into the file (ComputeResources.WeightPieceBytes). Its length is known from their shapes.
internal sealed class ProtoParts
{
    private readonly List<(ProtoWriter? Fields, SavedTensor? Values)> _parts = [];

    public long Length { get; private set; }

    public ProtoParts Add(ProtoWriter fields)
    {
        _parts.Add((fields, null));
        Length += fields.Length;
        return this;
    }

    public ProtoParts Message(int field, ProtoParts message)
    {
        Add(new ProtoWriter().Head(field, message.Length));
        _parts.AddRange(message._parts);
        Length += message.Length;
        return this;
    }

    // A tensor's values as little-endian float32 bytes.
    public ProtoParts Floats(int field, SavedTensor values)
    {
        long length = (long)values.Rows * values.Columns * sizeof(float);
        Add(new ProtoWriter().Head(field, length));
        _parts.Add((null, values));
        Length += length;
        return this;
    }

    public void WriteTo(Stream stream)
    {
        using var file = new PieceWriter(stream);
        foreach (var (fields, values) in _parts)
        {
            if (values is null)
            {
                file.Finish();
                fields!.WriteTo(stream);
                continue;
            }

            WeightEncoding.Write(file, values, ElementType.Float32);
            values.Release();
        }

        file.Finish();
    }
}
