// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.IO.Compression;
using System.Text;

namespace Idrak.Abstraction.Formats;

/// <summary>
/// Files of text and rows, packed with gzip or not, opened and made the same way: a file is read by what it holds (gzip is
/// known by its first bytes, whatever the file is called), and made by its name (.gz packs it). A packed file is written in
/// pieces that are whole by themselves (gzip's members, which every reader takes one after another), one for each flush, so a
/// file whose writing was cut off reads up to its last flush.
/// </summary>
public static class PackedFiles
{
    // The endings of packed files and archives that are known, so that none is given to a file that is not one.
    private static readonly string[] Endings = [".gz", ".tgz", ".zip", ".tar", ".zst", ".bz2", ".xz", ".7z", ".rar", ".br", ".lz4"];

    /// <summary>The ending of <paramref name="path"/> that says it is packed or an archive (".gz", ".zip", ...), in lower case; null for none.</summary>
    public static string? EndingOf(string path)
    {
        ArgumentNullException.ThrowIfNull(path);
        string ending = Path.GetExtension(path).ToLowerInvariant();
        return Endings.Contains(ending) ? ending : null;
    }

    /// <summary>Opens a file to read what it holds, unpacked when it is gzip.</summary>
    public static Stream OpenRead(string path) => Unpacked(new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete, 1 << 16, FileOptions.SequentialScan));

    /// <summary>What <paramref name="stream"/> holds from where it stands, unpacked when it is gzip (told from its first bytes, so it must be one that can go back); it is closed with the stream given back.</summary>
    /// <exception cref="ArgumentException">The stream cannot go back.</exception>
    public static Stream Unpacked(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);
        if (!stream.CanSeek)
        {
            throw new ArgumentException("The stream cannot go back to its start.", nameof(stream));
        }

        long start = stream.Position;
        bool packed = stream.ReadByte() == 0x1F && stream.ReadByte() == 0x8B;
        stream.Position = start;
        return packed ? new GZipStream(stream, CompressionMode.Decompress) : stream;
    }

    /// <summary>Opens a text file to read (UTF-8 unless its first bytes say another Unicode encoding), unpacked when it is gzip.</summary>
    public static StreamReader OpenText(string path) => new(OpenRead(path), Encoding.UTF8);

    /// <summary>The lines of a text file, read as they are asked for, unpacked when it is gzip.</summary>
    public static IEnumerable<string> ReadLines(string path)
    {
        using var reader = OpenText(path);
        while (reader.ReadLine() is { } line)
        {
            yield return line;
        }
    }

    /// <summary>A whole text file, unpacked when it is gzip.</summary>
    public static string ReadAllText(string path)
    {
        using var reader = OpenText(path);
        return reader.ReadToEnd();
    }

    /// <summary>
    /// Makes a file, packed when its name ends in .gz; with <paramref name="append"/>, one that is there is gone on with. Others may
    /// read it meanwhile: after every flush it is whole as far as it goes.
    /// </summary>
    public static Stream Create(string path, bool append = false)
    {
        ArgumentNullException.ThrowIfNull(path);
        var file = new FileStream(path, append ? FileMode.Append : FileMode.Create, FileAccess.Write, FileShare.Read, 1 << 16);
        return EndingOf(path) == ".gz" ? new Members(file) : file;
    }

    /// <summary>Makes a text file (UTF-8 without a byte order mark), packed when its name ends in .gz (<see cref="Create"/>).</summary>
    public static StreamWriter CreateText(string path, bool append = false) => new(Create(path, append), new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));

    // Gzip written a member a flush. Between two of them it can be moved and cut as the file itself: a place is a member's start.
    private sealed class Members(FileStream file) : Stream
    {
        private GZipStream? _member;

        public override bool CanRead => false;

        public override bool CanSeek => file.CanSeek;

        public override bool CanWrite => true;

        public override long Length
        {
            get
            {
                Flush();
                return file.Length;
            }
        }

        public override long Position
        {
            get
            {
                Flush();
                return file.Position;
            }

            set
            {
                Flush();
                file.Position = value;
            }
        }

        public override void Write(ReadOnlySpan<byte> buffer)
        {
            if (buffer.Length > 0)
            {
                (_member ??= new GZipStream(file, CompressionLevel.Optimal, leaveOpen: true)).Write(buffer);
            }
        }

        public override void Write(byte[] buffer, int offset, int count) => Write(buffer.AsSpan(offset, count));

        public override void Flush()
        {
            _member?.Dispose();
            _member = null;
            file.Flush();
        }

        public override long Seek(long offset, SeekOrigin origin)
        {
            Flush();
            return file.Seek(offset, origin);
        }

        public override void SetLength(long value)
        {
            Flush();
            file.SetLength(value);
        }

        public override int Read(byte[] buffer, int offset, int count) => throw new NotSupportedException();

        protected override void Dispose(bool disposing)
        {
            if (disposing)
            {
                Flush();
                file.Dispose();
            }

            base.Dispose(disposing);
        }
    }
}
