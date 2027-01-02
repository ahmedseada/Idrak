// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text.Json.Nodes;
using Idrak.Cli.Commands.Train;
using Idrak.Data;
using Idrak.Imaging;

namespace Idrak.Cli.Shared;

/// <summary>A picture a command reads in its turn: an image file, or a document's page as it was drawn. Its pixels are made each time they are asked for and never kept.</summary>
/// <param name="Index">Its place among the command's pictures, from 0.</param>
/// <param name="Name">What results call it: the file as it was given, or the document and the page's number (<c>scans/report.pdf, page 3</c>).</param>
/// <param name="Stem">The start of the name of a file written for it: the file's own without its ending, or <c>report.pdf.page-3</c>.</param>
/// <param name="Width">Its width in pixels.</param>
/// <param name="Height">Its height in pixels.</param>
/// <param name="Held">The bytes it takes while it waits: a drawn page's, none for a file.</param>
/// <param name="Decode">Makes its pixels.</param>
internal sealed record PictureItem(int Index, string Name, string Stem, int Width, int Height, long Held, Func<ImageData> Decode);

/// <summary>
/// The pictures a command line names: files, folders, patterns, and documents, whose pages are drawn. Everything that can be
/// wrong with them is found when they are opened (<see cref="Open"/>): a file that is not there or that no codec reads, a
/// document that is damaged, locked, without the pages asked for, past a limit or without a page that can be drawn. Then they are
/// given one after another (<see cref="Items"/>), a page drawn when its turn comes, so any number of them takes no more memory than a few.
/// </summary>
internal sealed class PictureFiles
{
    private readonly record struct ImageFile(string Path, int Width, int Height);

    // Image files, or a document.
    private readonly record struct Source(ImageFile[] Files, string? Document);

    private readonly CommandContext _context;
    private readonly bool _skipDamaged;
    private readonly List<(int Before, string Name, string Why)> _left = [];
    private readonly List<Source> _sources = [];
    private readonly DocumentInputOptions? _options;

    private PictureFiles(CommandContext context, DocumentInputOptions? options, bool skipDamaged) => (_context, _options, _skipDamaged) = (context, options, skipDamaged);

    /// <summary>How many pictures there are; a document's pages that cannot be drawn are taken off as they are met.</summary>
    public long Count { get; private set; }

    /// <summary>The pictures left out because they are damaged, in the order given, each with the reason: none unless they may be (<see cref="Open"/>).</summary>
    public IReadOnlyList<(string Name, string Why)> Left => [.. _left.OrderBy(l => l.Before).Select(l => (l.Name, l.Why))];

    /// <summary>Finds and checks the pictures <paramref name="inputs"/> name; with <paramref name="skipDamaged"/>, those that cannot be read are left out and named (<see cref="Left"/>) instead.</summary>
    /// <exception cref="UsageException">None was found, one is not there, or a document cannot be given.</exception>
    /// <exception cref="InvalidDataException">No codec reads a file.</exception>
    public static PictureFiles Open(CommandContext context, IReadOnlyList<string> inputs, bool skipDamaged = false)
    {
        inputs = DocumentInputs.Matched(inputs);
        bool[] documents = [.. inputs.Select(DocumentInputs.IsDocument)];
        var pictures = new PictureFiles(context, documents.Contains(true) ? DocumentInputs.Options(context, DocumentInputModes.Images) : null, skipDamaged);
        var seen = new HashSet<string>(StringComparer.Ordinal);
        for (int i = 0; i < inputs.Count; i++)
        {
            pictures.Add(documents[i] ? new Source([], inputs[i]) : new Source(pictures.Headers(ImageModelFiles.Expand([inputs[i]], seen)), null));
        }

        return pictures.Count > 0 ? pictures
            : pictures._left.Count > 0 ? throw new InvalidDataException(Messages.T("None of the {0} images can be read: {1}", pictures._left.Count, pictures._left[0].Why))
            : throw new UsageException($"No images in {string.Join(", ", inputs)} (the codecs read {string.Join(", ", ImageFiles.DecodedExtensions)}).");
    }

    private void Add(Source source)
    {
        long count = source.Document is { } document ? Checked(document) : source.Files.Length;
        if (count > 0)
        {
            _sources.Add(source);
            Count += count;
        }
    }

    private ImageFile[] Headers(IReadOnlyList<string> files)
    {
        var read = new List<ImageFile>(files.Count);
        foreach (string file in files)
        {
            if (ImageCodecs.ReadInfo(file) is { } info)
            {
                read.Add(new ImageFile(file, info.Width, info.Height));
                continue;
            }

            string why = $"{file}: not an image format of the registered codecs ({string.Join(", ", ImageCodecs.Names)}).";
            if (!_skipDamaged)
            {
                throw new InvalidDataException(why);
            }

            _left.Add(((int)Count + read.Count, file, why));
        }

        return [.. read];
    }

    /// <summary>The pixels of <paramref name="picture"/>; null where it is damaged and may be left out, which is noted (<see cref="Left"/>).</summary>
    public ImageData? Decode(PictureItem picture)
    {
        try
        {
            return picture.Decode();
        }
        catch (Exception e) when (_skipDamaged && e is InvalidDataException or IOException or UnauthorizedAccessException || _skipDamaged && e is NotSupportedException and not NotRegisteredException)
        {
            lock (_left)
            {
                if (!_left.Exists(l => l.Name == picture.Name && l.Before == picture.Index))
                {
                    _left.Add((picture.Index, picture.Name, e.Message));
                }
            }

            return null;
        }
    }

    /// <summary>Names the pictures left out on the error output and in <paramref name="json"/>, and gives the command's exit code: <see cref="ExitCodes.Partial"/> where there are any, or <see cref="ExitCodes.Failed"/> when <paramref name="done"/>, the number that could be read, is 0.</summary>
    public int Named(long done, JsonObject? json = null)
    {
        var left = Left;
        if (left.Count == 0)
        {
            return ExitCodes.Ok;
        }

        _context.Error(Messages.T("{0} images could not be read and were left out:", left.Count));
        foreach (var (name, why) in left)
        {
            _context.Error($"  {(why.StartsWith(name, StringComparison.Ordinal) ? why : $"{name}: {why}")}");
        }

        json?.Add("left_out", new JsonArray([.. left.Select(l => (JsonNode)new JsonObject { ["file"] = l.Name, ["why"] = l.Why })]));
        return done > 0 ? ExitCodes.Partial : ExitCodes.Failed;
    }

    // The number of a document's pages asked for, once it is known that they can be given: its limits, and its first page that can be drawn; 0 for a damaged one that is left out.
    private long Checked(string path)
    {
        if (_skipDamaged && File.Exists(path))
        {
            try
            {
                DocumentInput.Open(path, _options!).Dispose();
            }
            catch (Exception e) when (e is InvalidDataException or IOException or UnauthorizedAccessException)
            {
                _left.Add(((int)Count, path, e.Message));
                return 0;
            }
        }

        using var document = DocumentInputs.Open(path, _options!);
        if (_options!.MaxTotalPixels is > 0 and var most && _options.OverLimit == DocumentOverLimit.Refuse && document.PicturePixels(_context.Cancellation) is var pixels && pixels > most)
        {
            throw new UsageException(string.Create(CultureInfo.InvariantCulture,
                $"{path}: the pictures of its pages take {pixels:N0} pixels together, past the limit of {most:N0} (max_total_pixels): choose fewer pages ({DocumentInputs.PagesOption}, or {DocumentInputs.SettingOption} with the limit named)"));
        }

        using var pages = Pages(document).GetEnumerator();
        while (pages.MoveNext())
        {
            if (pages.Current.Picture is not null)
            {
                return document.SelectedCount;
            }
        }

        if (!_skipDamaged)
        {
            throw new UsageException($"{path}: none of its pages could be drawn.");
        }

        _left.Add(((int)Count, path, "none of its pages could be drawn"));
        return 0;
    }

    /// <summary>The pictures in the order given, each found or drawn when it is asked for.</summary>
    public IEnumerable<PictureItem> Items()
    {
        int index = 0;
        foreach (var source in _sources)
        {
            foreach (var (path, width, height) in source.Files)
            {
                yield return new PictureItem(index++, path, Path.GetFileNameWithoutExtension(path), width, height, 0, () => ImageCodecs.Decode(path));
            }

            if (source.Document is not { } given)
            {
                continue;
            }

            using var document = DocumentInputs.Open(given, _options!);
            var encoder = ImageEncoders.Get(_options!.ImageFormat);
            string digits = "D" + document.PageCount.ToString(CultureInfo.InvariantCulture).Length.ToString(CultureInfo.InvariantCulture);   // so the names sort as the pages do
            foreach (var page in Pages(document))
            {
                foreach (var note in page.Notes)
                {
                    _context.Error(DocumentInputs.Worded($"{document.Name}: page {page.Number.ToString(CultureInfo.InvariantCulture)}: {note.Detail}"));
                }

                if (page.Picture is not { } picture)
                {
                    Count--;
                    if (_skipDamaged)
                    {
                        _left.Add((index, $"{given}, page {page.Number.ToString(CultureInfo.InvariantCulture)}", page.Notes.Count > 0 ? page.Notes[0].Detail : "it has no picture"));
                    }

                    continue;
                }

                // Kept as the encoded image a page is given as, a small part of its pixels, until it is read.
                byte[] bytes = encoder.Encode(picture);
                yield return new PictureItem(index++, $"{given}, page {page.Number.ToString(CultureInfo.InvariantCulture)}",
                    $"{document.Name}.page-{page.Number.ToString(digits, CultureInfo.InvariantCulture)}", picture.Width, picture.Height, bytes.Length, () => ImageCodecs.Decode(bytes));
            }
        }
    }

    // A document's pages, a refusal worded for the command line.
    private IEnumerable<DocumentInputPage> Pages(DocumentInput document)
    {
        IEnumerator<DocumentInputPage>? pages = null;
        try
        {
            while (Next())
            {
                yield return pages!.Current;
            }
        }
        finally
        {
            pages?.Dispose();
        }

        bool Next()
        {
            try
            {
                pages ??= document.Read(_context.Cancellation).GetEnumerator();
                return pages.MoveNext();
            }
            catch (DocumentInputException e)
            {
                throw new UsageException(DocumentInputs.Remedied(e));
            }
        }
    }
}
