// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Cli.Shared;

namespace Idrak.Cli.Commands.Data;

/// <summary>
/// The written pages <c>idrak data font-from</c> reads: image files, folders of them, and documents, each page an image.
/// A document's page that is one scan is its image as stored, pixel for pixel; any other (written on a tablet, drawn, with
/// ink annotations) is drawn with everything on it, at its largest image's own resolution or the one asked for.
/// </summary>
internal sealed class FontPages : IDisposable
{
    // The least and most resolution a page is drawn at for its image's sake.
    private const float LeastDpi = 100f, MostDpi = 600f;

    private readonly List<(string Name, Func<ImageData> Read)> _pages = [];
    private readonly List<IDocument> _documents = [];

    private FontPages()
    {
    }

    /// <summary>How many pages there are.</summary>
    public int Count => _pages.Count;

    /// <summary>What page <paramref name="index"/> is called in messages ("scan.pdf page 3").</summary>
    public string Name(int index) => _pages[index].Name;

    /// <summary>Page <paramref name="index"/>'s pixels, decoded or drawn now.</summary>
    public ImageData Read(int index) => _pages[index].Read();

    /// <summary>The pages of <paramref name="inputs"/>, in order (a folder's files by name); documents' pages without a scan drawn at <paramref name="dpi"/>.</summary>
    /// <exception cref="UsageException">An input that is not there, or is neither an image nor a document.</exception>
    public static FontPages Open(IReadOnlyList<string> inputs, float dpi, string? password)
    {
        var pages = new FontPages();
        try
        {
            foreach (string input in inputs)
            {
                if (Directory.Exists(input))
                {
                    var files = Directory.EnumerateFiles(input).Where(f => ImageCodecs.CanDecode(f) || DocumentFormats.CanOpen(f)).Order(StringComparer.OrdinalIgnoreCase).ToList();
                    if (files.Count == 0)
                    {
                        throw new UsageException($"{input} holds no image and no document ({Readable()}).");
                    }

                    files.ForEach(f => pages.Add(f, dpi, password));
                }
                else if (File.Exists(input))
                {
                    pages.Add(input, dpi, password);
                }
                else
                {
                    throw new UsageException($"{input} is not there.");
                }
            }

            return pages;
        }
        catch
        {
            pages.Dispose();
            throw;
        }
    }

    private static string Readable() => string.Join(", ", ImageCodecs.Extensions.Concat(DocumentFormats.Extensions));

    private void Add(string file, float dpi, string? password)
    {
        string name = Path.GetFileName(file);
        if (ImageCodecs.CanDecode(file))
        {
            _pages.Add((name, () => ImageCodecs.Decode(file)));
        }
        else if (DocumentFormats.CanOpen(file))
        {
            IDocument document;
            try
            {
                document = DocumentFormats.Open(file, new DocumentOptions { Password = password });
            }
            catch (Exception e) when (e is InvalidDataException or NotSupportedException or IOException or UnauthorizedAccessException)
            {
                throw new UsageException($"{file}: {e.Message}");
            }

            _documents.Add(document);
            for (int i = 0; i < document.PageCount; i++)
            {
                int index = i;
                _pages.Add((document.PageCount == 1 ? name : string.Create(CultureInfo.InvariantCulture, $"{name} page {i + 1}"), () => Page(document, index, dpi)));
            }
        }
        else
        {
            throw new UsageException($"{file} is neither an image nor a document idrak reads ({Readable()}).");
        }
    }

    // A document's page as pixels: its scan as stored when that is all it shows, else drawn.
    private static ImageData Page(IDocument document, int index, float dpi)
    {
        const DocumentParts Shown = DocumentParts.Text | DocumentParts.Images | DocumentParts.Paths | DocumentParts.Annotations;
        var page = document.ReadPage(index, Shown);
        var scan = page.Images.Where(i => i.Stencil is null).MaxBy(i => i.Box.Width * i.Box.Height);
        if (scan is not null && Covers(scan, page) && page.Images.Count == 1 && page.Paths.Count == 0 && page.Annotations.Count == 0 && page.Shadings.Count == 0
            && page.Runs.All(r => r.Mode == DocumentTextMode.Hidden))
        {
            return scan.Decode();
        }

        // The resolution the largest image that covers much of the page was scanned at.
        if (scan is not null && scan.Box.Width * scan.Box.Height > 0.25f * page.Width * page.Height)
        {
            dpi = Math.Clamp(72f * Math.Max(scan.PixelWidth / scan.Box.Width, scan.PixelHeight / scan.Box.Height), LeastDpi, MostDpi);
        }

        return document.DrawPage(index, new DocumentDrawOptions { Dpi = dpi, Parts = Shown }).Image;
    }

    // Whether an image stands upright over nearly the whole page.
    private static bool Covers(DocumentImage image, DocumentPage page)
    {
        var (matrix, upright) = (image.Placement, DocumentMatrix.FromBox(image.Box));
        float near = 0.01f * Math.Max(page.Width, page.Height);
        return image.Box.Width * image.Box.Height >= 0.9f * page.Width * page.Height && Math.Abs(matrix.B) < near && Math.Abs(matrix.C) < near
               && Math.Abs(matrix.A - upright.A) < near && Math.Abs(matrix.D - upright.D) < near;
    }

    /// <summary>The fonts of <paramref name="paths"/>, folders and files, in order.</summary>
    /// <exception cref="UsageException">None given (<paramref name="missing"/> says what for), one that is not there, or no font in them.</exception>
    public static IReadOnlyList<IFontFace> Fonts(IReadOnlyList<string> paths, string missing)
    {
        if (paths.Count == 0)
        {
            throw new UsageException($"{missing} ({FontMapSettings.FontFiles()}).");
        }

        var fonts = new List<IFontFace>();
        foreach (string path in paths)
        {
            try
            {
                fonts.AddRange(Directory.Exists(path) ? FontFormats.ReadFolder(path) : File.Exists(path) ? FontFormats.Read(path) : throw new UsageException($"{path} is not there."));
            }
            catch (Exception e) when (e is InvalidDataException or NotSupportedException or IOException or UnauthorizedAccessException)
            {
                throw new UsageException($"{path}: {e.Message}");
            }
        }

        return fonts.Count > 0 ? fonts : throw new UsageException($"No font was read from {string.Join(", ", paths)} ({FontMapSettings.FontFiles()}).");
    }

    public void Dispose() => _documents.ForEach(d => d.Dispose());
}
