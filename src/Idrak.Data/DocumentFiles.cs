// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Runtime.InteropServices;
using Idrak.Data.Pdf;

namespace Idrak.Data;

/// <summary>
/// Document files opened through Idrak.Data's own formats, or the ones a caller hands over: a file's format is the first
/// of them, asked in order, that takes the file's first bytes (<see cref="IDocumentFormat.Accepts"/>, given
/// <see cref="DocumentFormats.HeaderBytes"/>). No format takes a file: it is refused naming the formats asked.
/// </summary>
public static class DocumentFiles
{
    /// <summary>Idrak.Data's formats, in the order they are asked: "pdf".</summary>
    public static IReadOnlyList<IDocumentFormat> Formats { get; } = Array.AsReadOnly<IDocumentFormat>([new PdfFormat()]);

    private static readonly PdfWriter Pdf = new();

    /// <summary>Idrak.Data's writer for the document format <paramref name="format"/> (a document's <see cref="IDocument.Format"/>): "pdf" (<see cref="PdfWriter"/>), by a fixed switch, case ignored.</summary>
    /// <exception cref="NotSupportedException">Another format: not registered.</exception>
    public static IDocumentWriter WriterOf(string format)
    {
        ArgumentNullException.ThrowIfNull(format);
        return string.Equals(format, PdfFormat.FormatName, StringComparison.OrdinalIgnoreCase) ? Pdf
            : throw new NotSupportedException($"The document writer '{format}' is not registered (Idrak.Data's: {PdfFormat.FormatName}).");
    }

    /// <summary>The first of <paramref name="formats"/> (null: <see cref="Formats"/>) that takes a file starting with <paramref name="header"/>, or null when none does.</summary>
    public static IDocumentFormat? Detect(ReadOnlySpan<byte> header, IReadOnlyList<IDocumentFormat>? formats = null)
    {
        header = header[..Math.Min(header.Length, DocumentFormats.HeaderBytes)];
        foreach (var format in formats ?? Formats)
        {
            if (format.Accepts(header))
            {
                return format;
            }
        }

        return null;
    }

    /// <summary>Opens the document file <paramref name="path"/> with the format its first bytes name; the file is closed with the document.</summary>
    /// <exception cref="InvalidDataException">None of the formats takes the file, or it is damaged.</exception>
    public static IDocument Open(string path, DocumentOptions? options = null, IReadOnlyList<IDocumentFormat>? formats = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 4096, FileOptions.RandomAccess);
        try
        {
            return new OwningDocument(Open(stream, path, options, formats), stream);
        }
        catch
        {
            stream.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Opens the document <paramref name="stream"/> holds (seekable, the file from its start) with the format its first
    /// bytes name. The stream stays the caller's, to dispose after the document.
    /// </summary>
    /// <exception cref="ArgumentException">The stream cannot seek (copy it into memory or a file first).</exception>
    /// <exception cref="InvalidDataException">None of the formats takes the file, or it is damaged.</exception>
    public static IDocument Open(Stream stream, string name, DocumentOptions? options = null, IReadOnlyList<IDocumentFormat>? formats = null)
    {
        ArgumentNullException.ThrowIfNull(stream);
        ArgumentNullException.ThrowIfNull(name);
        if (!stream.CanSeek || !stream.CanRead)
        {
            throw new ArgumentException($"{name}: a document is opened from a stream that reads and seeks; copy it into memory or a file first.", nameof(stream));
        }

        formats ??= Formats;
        options ??= new DocumentOptions();
        byte[] head = ArrayPool<byte>.Shared.Rent(DocumentFormats.HeaderBytes);
        IDocumentFormat? format;
        try
        {
            stream.Position = 0;
            int length = stream.ReadAtLeast(head.AsSpan(0, DocumentFormats.HeaderBytes), DocumentFormats.HeaderBytes, throwOnEndOfStream: false);
            format = Detect(head.AsSpan(0, length), formats);
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(head);
        }

        if (format is null)
        {
            throw new InvalidDataException($"{name}: not a document of the formats asked ({string.Join(", ", formats.Select(f => f.Name))}).");
        }

        stream.Position = 0;
        return OpenWith(format, stream, name, options);
    }

    /// <summary>Opens a document held in memory (kept by the document, not copied when it is an array's) with the format its first bytes name.</summary>
    /// <exception cref="InvalidDataException">None of the formats takes the bytes, or they are damaged.</exception>
    public static IDocument Open(ReadOnlyMemory<byte> file, string name, DocumentOptions? options = null, IReadOnlyList<IDocumentFormat>? formats = null)
    {
        ArgumentNullException.ThrowIfNull(name);
        var stream = MemoryMarshal.TryGetArray(file, out var segment)
            ? new MemoryStream(segment.Array!, segment.Offset, segment.Count, writable: false, publiclyVisible: true)
            : new MemoryStream(file.ToArray(), writable: false);
        return Open(stream, name, options, formats);
    }

    /// <summary>
    /// The document a format opened, behind the wrapper <see cref="Open(string, DocumentOptions?, IReadOnlyList{IDocumentFormat}?)"/>
    /// puts around a file it opened: what a writer of the same format edits or copies pages from, since it reads its own
    /// documents' objects. Any other document is given back as it is (the wrapper still owns the file: dispose it, not what
    /// this gives).
    /// </summary>
    public static IDocument Unwrap(IDocument document)
    {
        ArgumentNullException.ThrowIfNull(document);
        while (document is OwningDocument owning)
        {
            document = owning.Inner;
        }

        return document;
    }

    // Opens with one format, its errors worded with the file's name.
    private static IDocument OpenWith(IDocumentFormat format, Stream stream, string name, DocumentOptions options)
    {
        try
        {
            return format.Open(stream, name, options);
        }
        catch (Exception e) when (e is IndexOutOfRangeException or ArgumentOutOfRangeException or EndOfStreamException
                                      || (e is ArgumentException && e is not ArgumentNullException))
        {
            throw new InvalidDataException($"{name}: a damaged {format.Name} document ({e.Message}).", e);
        }
        catch (InvalidDataException e) when (!e.Message.StartsWith(name, StringComparison.Ordinal))
        {
            throw new InvalidDataException($"{name}: {e.Message}", e);
        }
    }

    // A document opened from a file this class owns: the file is closed after the document.
    private sealed class OwningDocument(IDocument inner, Stream stream) : IDocument
    {
        public IDocument Inner => inner;

        public string Format => inner.Format;

        public DocumentInfo Info => inner.Info;

        public int PageCount => inner.PageCount;

        public IReadOnlyList<DocumentAttachment> Attachments => inner.Attachments;

        public IReadOnlyList<DocumentField> Fields => inner.Fields;

        public IReadOnlyList<DocumentOutline> Outline => inner.Outline;

        public IReadOnlyList<DocumentSignature> Signatures => inner.Signatures;

        public IReadOnlyList<DocumentDestination> Destinations => inner.Destinations;

        public DocumentFormTemplate? FormTemplate => inner.FormTemplate;

        public DocumentPage ReadPage(int index, DocumentParts parts) => inner.ReadPage(index, parts);

        public DocumentDrawing DrawPage(int index, DocumentDrawOptions options) => inner.DrawPage(index, options);

        public string? PageLabel(int index) => inner.PageLabel(index);

        public void Dispose()
        {
            try
            {
                inner.Dispose();
            }
            finally
            {
                stream.Dispose();
            }
        }
    }
}
