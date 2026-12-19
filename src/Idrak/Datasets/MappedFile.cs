// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Globalization;
using System.IO.MemoryMappedFiles;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;

namespace Idrak.Datasets;

/// <summary>A file mapped read-only into memory: the operating system pages it in as it is read, so its size is not a limit.</summary>
internal sealed unsafe class MappedFile : IDisposable
{
    private readonly MemoryMappedFile _file;
    private readonly MemoryMappedViewAccessor _view;
    private byte* _pointer;

    public MappedFile(string path)
    {
        Length = new FileInfo(path).Length;
        if (Length == 0)
        {
            throw new InvalidDataException($"{path} is empty.");
        }

        _file = MemoryMappedFile.CreateFromFile(path, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
        _view = _file.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
        _view.SafeMemoryMappedViewHandle.AcquirePointer(ref _pointer);
        _pointer += _view.PointerOffset;
        Path = path;
    }

    /// <summary>The file.</summary>
    public string Path { get; }

    /// <summary>Its size in bytes.</summary>
    public long Length { get; }

    /// <summary><paramref name="length"/> bytes from <paramref name="offset"/>.</summary>
    public ReadOnlySpan<byte> Bytes(long offset, int length)
    {
        ObjectDisposedException.ThrowIf(_pointer == null, this);
        if (offset < 0 || length < 0 || offset + length > Length)
        {
            throw new ArgumentOutOfRangeException(nameof(offset), $"Bytes {offset} to {offset + length} are outside {Path} ({Length} bytes).");
        }

        return new ReadOnlySpan<byte>(_pointer + offset, length);
    }

    /// <summary>Little-endian float32 values from <paramref name="offset"/> into <paramref name="destination"/>.</summary>
    public void Floats(long offset, Span<float> destination)
    {
        var bytes = Bytes(offset, checked(destination.Length * sizeof(float)));
        if (BitConverter.IsLittleEndian)
        {
            MemoryMarshal.Cast<byte, float>(bytes).CopyTo(destination);
            return;
        }

        for (int i = 0; i < destination.Length; i++)
        {
            destination[i] = BinaryPrimitives.ReadSingleLittleEndian(bytes[(i * 4)..]);
        }
    }

    /// <summary>
    /// <paramref name="destination"/>'s values from the bytes at <paramref name="offset"/>, stored as <paramref name="type"/>:
    /// read through the type where they lie (float32's own words copied).
    /// </summary>
    public void Values(long offset, IElementType type, Span<float> destination)
    {
        if (type.Native == NativeKind.Float32)
        {
            Floats(offset, destination);
            return;
        }

        type.Read(Bytes(offset, checked((int)type.ByteCount(destination.Length))), destination);
    }

    public void Dispose()
    {
        if (_pointer != null)
        {
            _pointer = null;
            _view.SafeMemoryMappedViewHandle.ReleasePointer();
        }

        _view.Dispose();
        _file.Dispose();
    }
}

/// <summary>A NumPy .npy array file's header: its element type, shape, and where the data starts.</summary>
internal sealed record NpyHeader(IElementType Type, int[] Shape, long DataOffset)
{
    /// <summary>Whether the file starts with the .npy magic.</summary>
    public static bool IsNpy(ReadOnlySpan<byte> start) => start.Length >= 6 && start[0] == 0x93 && start[1..6].SequenceEqual("NUMPY"u8);

    /// <summary>
    /// Reads the header (format versions 1 to 3): <c>{'descr': '&lt;f4', 'fortran_order': False, 'shape': (60000, 28, 28), }</c>.
    /// Little-endian values in C order are read in the type their descr names (<see cref="TypeOfDescr"/>); a big-endian or
    /// Fortran-order array is an error, and a descr the table does not hold is refused naming it.
    /// </summary>
    public static NpyHeader Read(MappedFile file)
    {
        var start = file.Bytes(0, (int)Math.Min(file.Length, 12));
        if (!IsNpy(start) || start.Length < 10)
        {
            throw new InvalidDataException($"{file.Path} is not a .npy file.");
        }

        int major = start[6];
        int headerLength = major == 1 ? BinaryPrimitives.ReadUInt16LittleEndian(start[8..]) : BinaryPrimitives.ReadInt32LittleEndian(start[8..]);
        int prefix = major == 1 ? 10 : 12;
        string text = (major == 3 ? Encoding.UTF8 : Encoding.Latin1).GetString(file.Bytes(prefix, headerLength));
        string descr = Field(text, "descr", "'([^']*)'") ?? throw new InvalidDataException($"{file.Path}: no 'descr' in the header {text}.");
        string order = Field(text, "fortran_order", "(True|False)") ?? "False";
        string shape = Field(text, "shape", @"\(([^)]*)\)") ?? throw new InvalidDataException($"{file.Path}: no 'shape' in the header {text}.");
        if (order == "True")
        {
            throw new InvalidDataException($"{file.Path} is in Fortran order; save it in C order (numpy.ascontiguousarray).");
        }

        if (descr.StartsWith('>'))
        {
            throw new InvalidDataException($"{file.Path} is big-endian ('{descr}'); save it little-endian (array.astype(array.dtype.newbyteorder('<'))).");
        }

        var type = TypeOfDescr(descr) ?? throw new NotSupportedException(
            $"{file.Path}: the element type '{descr}' has no element type here (read: f2, f4, f8, i1, i2, i4, i8, u1, u2, u4, u8, b1, little-endian).");
        int[] dims = [.. shape.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Select(d => int.Parse(d, CultureInfo.InvariantCulture))];
        long offset = prefix + headerLength;
        long expected = type.ByteCount(dims.Aggregate(1L, (a, b) => a * b));
        if (offset + expected > file.Length)
        {
            throw new InvalidDataException($"{file.Path}: the shape ({shape}) needs {expected} bytes of data; the file has {file.Length - offset}.");
        }

        return new NpyHeader(type, dims, offset);
    }

    /// <summary>The element type of a .npy descr (the format's own names, little-endian or native order), or null for another.</summary>
    public static IElementType? TypeOfDescr(string descr) => descr switch
    {
        "<f4" or "=f4" => Idrak.Abstraction.Types.F32.Type,
        "<f8" or "=f8" => Idrak.Abstraction.Types.F64.Type,
        "<f2" or "=f2" => Idrak.Abstraction.Types.F16.Type,
        "|i1" or "<i1" or "=i1" => Idrak.Abstraction.Types.I8.Type,
        "|u1" or "<u1" or "=u1" => Idrak.Abstraction.Types.U8.Type,
        "|b1" or "<b1" or "=b1" => Idrak.Abstraction.Types.Bool.Type,
        "<i2" or "=i2" => Idrak.Abstraction.Types.I16.Type,
        "<u2" or "=u2" => Idrak.Abstraction.Types.U16.Type,
        "<i4" or "=i4" => Idrak.Abstraction.Types.I32.Type,
        "<u4" or "=u4" => Idrak.Abstraction.Types.U32.Type,
        "<i8" or "=i8" => Idrak.Abstraction.Types.I64.Type,
        "<u8" or "=u8" => Idrak.Abstraction.Types.U64.Type,
        _ => null,
    };

    private static string? Field(string header, string name, string value) =>
        Regex.Match(header, $"'{name}'\\s*:\\s*{value}") is { Success: true } m ? m.Groups[1].Value : null;
}
