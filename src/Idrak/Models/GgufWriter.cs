// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Text;

namespace Idrak.Models;

/// <summary>
/// A metadata entry of a GGUF file: its key, and its value as GGUF stores it (the value's type id, then the value):
/// copied whole from a file (<see cref="GgufFile.Entries"/>, every key's type as the file gave it) or made by
/// <see cref="Of(string, string)"/> and its overloads.
/// </summary>
/// <param name="Key">The key.</param>
/// <param name="Encoded">The value's bytes: its type id (four bytes, little-endian), then the value as GGUF lays it out.</param>
public sealed record GgufMetadataEntry(string Key, ReadOnlyMemory<byte> Encoded)
{
    /// <summary>A string value (type 8).</summary>
    public static GgufMetadataEntry Of(string key, string value)
    {
        ArgumentNullException.ThrowIfNull(value);
        var text = Encoding.UTF8.GetBytes(value);
        var bytes = new byte[4 + 8 + text.Length];
        BinaryPrimitives.WriteUInt32LittleEndian(bytes, 8);
        BinaryPrimitives.WriteUInt64LittleEndian(bytes.AsSpan(4), (ulong)text.Length);
        text.CopyTo(bytes.AsSpan(12));
        return new GgufMetadataEntry(key, bytes);
    }

    /// <summary>An unsigned 32-bit value (type 4).</summary>
    public static GgufMetadataEntry Of(string key, uint value)
    {
        var bytes = new byte[8];
        BinaryPrimitives.WriteUInt32LittleEndian(bytes, 4);
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(4), value);
        return new GgufMetadataEntry(key, bytes);
    }

    /// <summary>An unsigned 64-bit value (type 10).</summary>
    public static GgufMetadataEntry Of(string key, ulong value)
    {
        var bytes = new byte[12];
        BinaryPrimitives.WriteUInt32LittleEndian(bytes, 10);
        BinaryPrimitives.WriteUInt64LittleEndian(bytes.AsSpan(4), value);
        return new GgufMetadataEntry(key, bytes);
    }
}

/// <summary>
/// A tensor a GGUF file holds (<see cref="GgufWriter.Write(string, IReadOnlyList{GgufMetadataEntry}, IReadOnlyList{GgufTensorEntry})"/>): its name, its dimensions in ggml's order (the innermost,
/// a row's values, first), its type, and <paramref name="Data"/>, which writes exactly the type's bytes of its values
/// (<see cref="IElementType.ByteCount"/>) to the stream given, a piece at a time as it likes.
/// </summary>
/// <param name="Name">The tensor's name in the file.</param>
/// <param name="Dimensions">Its dimensions, ggml's order (the innermost first).</param>
/// <param name="Type">Its type: one GGUF has a type id for (<see cref="GgufFile.IdOfType"/>).</param>
/// <param name="Data">Writes its bytes.</param>
public sealed record GgufTensorEntry(string Name, long[] Dimensions, IElementType Type, Action<Stream> Data)
{
    /// <summary>The values it holds.</summary>
    public long Count => Dimensions.Aggregate(1L, (a, d) => a * d);

    /// <summary>The bytes its data takes.</summary>
    public long Bytes => Type.ByteCount(Count);
}

/// <summary>
/// Writes GGUF files (version 3), any stored type GGUF names: the header, the metadata entries as given, the tensor
/// index (each tensor's name, dimensions, type id and offset), then each tensor's data on the file's alignment
/// (<c>general.alignment</c> where the entries hold it, else 32), each written by its own writer as the file is written
/// (a tensor's bytes are never held whole). The file is written beside its path and moved over it once complete, so a
/// reader never sees a part of one.
/// </summary>
public static class GgufWriter
{
    /// <summary>The GGUF version written.</summary>
    public const int Version = 3;

    /// <summary>Writes <paramref name="tensors"/> with <paramref name="metadata"/> to <paramref name="path"/>.</summary>
    /// <exception cref="NotSupportedException">A tensor's type has no GGUF type id.</exception>
    /// <exception cref="InvalidDataException">A tensor wrote other than its bytes, or two entries share a key or a name.</exception>
    public static void Write(string path, IReadOnlyList<GgufMetadataEntry> metadata, IReadOnlyList<GgufTensorEntry> tensors)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        ArgumentNullException.ThrowIfNull(metadata);
        ArgumentNullException.ThrowIfNull(tensors);
        string full = Path.GetFullPath(path);
        Directory.CreateDirectory(Path.GetDirectoryName(full)!);
        string temporary = full + ".writing-" + Guid.NewGuid().ToString("N");
        try
        {
            using (var file = new FileStream(temporary, FileMode.CreateNew, FileAccess.Write, FileShare.None, 1 << 20, FileOptions.SequentialScan))
            {
                Write(file, metadata, tensors);
            }

            File.Move(temporary, full, overwrite: true);
        }
        catch
        {
            try
            {
                File.Delete(temporary);
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
                // left behind: the error that stopped the write is the one thrown
            }

            throw;
        }
    }

    /// <summary>Writes the file to <paramref name="output"/> from its current position.</summary>
    public static void Write(Stream output, IReadOnlyList<GgufMetadataEntry> metadata, IReadOnlyList<GgufTensorEntry> tensors)
    {
        ArgumentNullException.ThrowIfNull(output);
        var keys = new List<string>(metadata.Count);
        long alignment = 32;
        foreach (var entry in metadata)
        {
            if (keys.Contains(entry.Key))
            {
                throw new InvalidDataException($"GGUF metadata: the key '{entry.Key}' is given twice.");
            }

            keys.Add(entry.Key);
            var value = entry.Encoded.Span;
            if (entry.Key == "general.alignment" && value.Length >= 8 && BinaryPrimitives.ReadUInt32LittleEndian(value) == 4)
            {
                alignment = Math.Max(1, BinaryPrimitives.ReadUInt32LittleEndian(value[4..]));
            }
        }

        var word = new byte[8];
        void U32(uint v)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(word, v);
            output.Write(word, 0, 4);
        }

        void U64(ulong v)
        {
            BinaryPrimitives.WriteUInt64LittleEndian(word, v);
            output.Write(word);
        }

        void Str(string text)
        {
            var bytes = Encoding.UTF8.GetBytes(text);
            U64((ulong)bytes.Length);
            output.Write(bytes);
        }

        long start = output.Position;
        output.Write("GGUF"u8);
        U32(Version);
        U64((ulong)tensors.Count);
        U64((ulong)metadata.Count);
        foreach (var entry in metadata)
        {
            Str(entry.Key);
            output.Write(entry.Encoded.Span);
        }

        // Each tensor named once (the names sorted once, neighbours compared: no lookup).
        var names = tensors.Select(t => t.Name).ToArray();
        Array.Sort(names, StringComparer.Ordinal);
        for (int i = 1; i < names.Length; i++)
        {
            if (names[i] == names[i - 1])
            {
                throw new InvalidDataException($"GGUF tensors: '{names[i]}' is given twice.");
            }
        }

        long offset = 0;
        foreach (var tensor in tensors)
        {
            int id = GgufFile.IdOfType(tensor.Type) ?? throw new NotSupportedException($"'{tensor.Name}': {tensor.Type.Name} has no GGUF type id, so no GGUF file holds it.");
            Str(tensor.Name);
            U32((uint)tensor.Dimensions.Length);
            foreach (long d in tensor.Dimensions)
            {
                U64((ulong)d);
            }

            U32((uint)id);
            U64((ulong)offset);
            offset += (tensor.Bytes + alignment - 1) / alignment * alignment;
        }

        Pad(output, start, alignment);
        long dataStart = output.Position;
        long expected = 0;
        foreach (var tensor in tensors)
        {
            long before = output.Position;
            tensor.Data(output);
            long written = output.Position - before;
            if (written != tensor.Bytes)
            {
                throw new InvalidDataException($"GGUF tensor '{tensor.Name}' ({tensor.Type.Name}): {written} bytes written, {tensor.Bytes} expected.");
            }

            expected += (tensor.Bytes + alignment - 1) / alignment * alignment;
            Pad(output, dataStart, alignment);
        }

        if (output.Position - dataStart != expected)
        {
            throw new InvalidDataException($"GGUF data: {output.Position - dataStart} bytes written, {expected} laid out.");
        }
    }

    // Zero bytes up to the next multiple of `alignment` past `from`.
    private static void Pad(Stream output, long from, long alignment)
    {
        long over = (output.Position - from) % alignment;
        if (over != 0)
        {
            output.Write(new byte[alignment - over]);
        }
    }
}
