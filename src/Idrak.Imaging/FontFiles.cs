// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging;

/// <summary>
/// Font files read through Idrak.Imaging's own formats, or the ones a caller hands over: a file's format is the first of
/// them, asked in order, that takes the file's first bytes (<see cref="IFontFormat.Accepts"/>); a folder's font files are
/// those whose extension one of the formats lists. No format takes a file: it is refused naming the formats asked.
/// </summary>
public static class FontFiles
{
    /// <summary>
    /// Idrak.Imaging's formats, in the order they are asked: "opentype" (.ttf, .otf, .ttc), then "cff" and "type1" (bare
    /// programs, as documents embed them: read by their first bytes, no file extension).
    /// </summary>
    public static IReadOnlyList<IFontFormat> Formats { get; } = Array.AsReadOnly<IFontFormat>([new OpenTypeFormat(), new CffFontFormat(), new Type1FontFormat()]);

    /// <summary>The faces of a font file held in memory (kept by the faces, not copied), read by the first of <paramref name="formats"/> (null: <see cref="Formats"/>) that takes its first bytes.</summary>
    /// <exception cref="InvalidDataException">None of the formats takes the file, or it is damaged.</exception>
    public static IReadOnlyList<IFontFace> Read(ReadOnlyMemory<byte> file, string name, IReadOnlyList<IFontFormat>? formats = null)
    {
        ArgumentNullException.ThrowIfNull(name);
        formats ??= Formats;
        var header = file.Span[..Math.Min(file.Length, FontFormats.HeaderBytes)];
        foreach (var format in formats)
        {
            if (format.Accepts(header))
            {
                try
                {
                    return format.Read(file, name);
                }
                catch (Exception e) when (e is IndexOutOfRangeException or ArgumentOutOfRangeException or ArgumentException or EndOfStreamException)
                {
                    throw new InvalidDataException($"{name}: a damaged {format.Name} file ({e.Message}).", e);
                }
            }
        }

        throw new InvalidDataException($"{name}: not a font of the formats asked ({string.Join(", ", formats.Select(f => f.Name))}).");
    }

    /// <summary>The faces of the font file at <paramref name="path"/> (see <see cref="Read(ReadOnlyMemory{byte}, string, IReadOnlyList{IFontFormat}?)"/>).</summary>
    /// <exception cref="InvalidDataException">None of the formats takes the file, or it is damaged.</exception>
    public static IReadOnlyList<IFontFace> Read(string path, IReadOnlyList<IFontFormat>? formats = null) =>
        Read(File.ReadAllBytes(path), Path.GetFileNameWithoutExtension(path), formats);

    /// <summary>
    /// The faces of every font file under <paramref name="folder"/> (and its subfolders) whose extension one of
    /// <paramref name="formats"/> (null: <see cref="Formats"/>) lists, case ignored, in path order.
    /// </summary>
    /// <exception cref="InvalidDataException">A file with such an extension that none of the formats takes, or a damaged one.</exception>
    public static IReadOnlyList<IFontFace> ReadFolder(string folder, IReadOnlyList<IFontFormat>? formats = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(folder);
        formats ??= Formats;
        var faces = new List<IFontFace>();
        foreach (string path in Directory.EnumerateFiles(folder, "*", SearchOption.AllDirectories).Order(StringComparer.Ordinal))
        {
            if (Listed(formats, Path.GetExtension(path)))
            {
                faces.AddRange(Read(path, formats));
            }
        }

        return faces;
    }

    // Whether one of the formats lists the extension (each format's own list asked in turn).
    private static bool Listed(IReadOnlyList<IFontFormat> formats, string extension)
    {
        if (extension.Length == 0)
        {
            return false;
        }

        foreach (var format in formats)
        {
            foreach (string own in format.Extensions)
            {
                if (string.Equals(own, extension, StringComparison.OrdinalIgnoreCase))
                {
                    return true;
                }
            }
        }

        return false;
    }
}
