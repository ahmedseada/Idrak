// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging;

/// <summary>
/// Font files read through Idrak.Imaging's own formats, or the ones a caller hands over: a file's format is the first of
/// them, asked in order, that takes the file's first bytes (<see cref="IFontFormat.Accepts"/>); a folder's font files are
/// those whose extension one of the formats lists. No format takes a file: it is refused naming the formats asked. Each
/// face read is then mapped (<see cref="Map(IFontFace, IReadOnlyList{FontMap}?)"/>): by the map beside its file when there
/// is one (<see cref="FontMaps.Sidecars"/>), else by the first of the caller's maps, then of <see cref="LibraryMaps"/>
/// (while <see cref="FontMaps.Builtin"/>), that fits it; a face no map fits is the face read. A mapped face holds its map
/// (<see cref="FontMaps.MappedBy"/>). Nothing is kept between reads: a caller keeps the faces it reads.
/// </summary>
public static class FontFiles
{
    /// <summary>
    /// Idrak.Imaging's formats, in the order they are asked: "opentype" (.ttf, .otf, .ttc), then "cff" and "type1" (bare
    /// programs, as documents embed them: read by their first bytes, no file extension).
    /// </summary>
    public static IReadOnlyList<IFontFormat> Formats { get; } = Array.AsReadOnly<IFontFormat>([new OpenTypeFormat(), new CffFontFormat(), new Type1FontFormat()]);

    /// <summary>Idrak.Imaging's font writers: "truetype" (<see cref="TrueTypeWriter"/>, .ttf).</summary>
    public static IReadOnlyList<IFontWriter> Writers { get; } = Array.AsReadOnly<IFontWriter>([new TrueTypeWriter()]);

    /// <summary>
    /// The font writer <paramref name="name"/> names (case ignored): the first of <paramref name="own"/> (the caller's) of
    /// that name, else the library's (<see cref="Writers"/>).
    /// </summary>
    /// <exception cref="NotSupportedException">Neither has it: the message names both lists.</exception>
    public static IFontWriter Writer(string name, IReadOnlyList<IFontWriter>? own = null)
    {
        ArgumentNullException.ThrowIfNull(name);
        string asked = name.Trim();
        return FirstNamed(own, asked) ?? FirstNamed(Writers, asked)
            ?? throw new NotSupportedException($"The font writer '{name}' is not registered ({WritersListed(own)}).");
    }

    /// <summary>
    /// The font writer that writes files named like <paramref name="path"/>: the first of <paramref name="own"/> (the
    /// caller's), then of <see cref="Writers"/>, whose extensions list the path's (case ignored).
    /// </summary>
    /// <exception cref="NotSupportedException">None lists it: the message names the writers and their extensions.</exception>
    public static IFontWriter WriterFor(string path, IReadOnlyList<IFontWriter>? own = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        string extension = Path.GetExtension(path);
        return FirstWriting(own, extension) ?? FirstWriting(Writers, extension)
            ?? throw new NotSupportedException($"No font writer writes '{extension}' files ({WritersListed(own)}).");
    }

    /// <summary>Writes <paramref name="face"/> to the file <paramref name="path"/> (its folder made) with the writer of its extension (<see cref="WriterFor"/>).</summary>
    /// <exception cref="NotSupportedException">No writer writes the extension.</exception>
    public static void Save(IFontFace face, string path, FontWriteOptions? options = null, IReadOnlyList<IFontWriter>? own = null)
    {
        ArgumentNullException.ThrowIfNull(face);
        var writer = WriterFor(path, own);
        string? folder = Path.GetDirectoryName(Path.GetFullPath(path));
        if (folder is not null)
        {
            Directory.CreateDirectory(folder);
        }

        using var stream = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None);
        writer.Write(face, stream, options ?? new FontWriteOptions());
    }

    /// <summary>Writes <paramref name="face"/> to <paramref name="destination"/> with the writer <paramref name="name"/> names (<see cref="Writer"/>; the stream stays the caller's).</summary>
    /// <exception cref="NotSupportedException">No writer of that name.</exception>
    public static void Write(IFontFace face, Stream destination, string name, FontWriteOptions? options = null, IReadOnlyList<IFontWriter>? own = null)
    {
        ArgumentNullException.ThrowIfNull(face);
        ArgumentNullException.ThrowIfNull(destination);
        Writer(name, own).Write(face, destination, options ?? new FontWriteOptions());
    }

    private static IFontWriter? FirstNamed(IReadOnlyList<IFontWriter>? writers, string name)
    {
        foreach (var writer in writers ?? [])
        {
            if (writer.Name.Equals(name, StringComparison.OrdinalIgnoreCase))
            {
                return writer;
            }
        }

        return null;
    }

    private static IFontWriter? FirstWriting(IReadOnlyList<IFontWriter>? writers, string extension)
    {
        if (extension.Length == 0)
        {
            return null;
        }

        foreach (var writer in writers ?? [])
        {
            foreach (string own in writer.Extensions)
            {
                if (string.Equals(own, extension, StringComparison.OrdinalIgnoreCase))
                {
                    return writer;
                }
            }
        }

        return null;
    }

    private static string WritersListed(IReadOnlyList<IFontWriter>? own) =>
        $"Idrak.Imaging's: {string.Join(", ", Writers.Select(w => $"{w.Name} ({string.Join(" ", w.Extensions)})"))}; handed over: "
        + (own is null || own.Count == 0 ? "none" : string.Join(", ", own.Select(w => $"{w.Name} ({string.Join(" ", w.Extensions)})")));

    private static readonly OpenTypeFontMapper OpenTypeMapper = new();

    // Idrak.Imaging's maps: its Resources/font-maps, read the first time they are asked for (they are the package's data).
    private static readonly Lazy<IReadOnlyList<FontMap>> Library = new(ReadLibraryMaps);

    /// <summary>
    /// The font maps Idrak.Imaging ships (the legacy layouts it knows: "arabic-pua-f200", then "arabic-glyph-names"), in
    /// the order they are tried, after the caller's.
    /// </summary>
    public static IReadOnlyList<FontMap> LibraryMaps => Library.Value;

    /// <summary>The mapper <see cref="FontMaps.Mapper"/> names, by a fixed switch over Idrak.Imaging's own (<see cref="FontMappers.OpenType"/>).</summary>
    /// <exception cref="NotSupportedException">Another name: not registered.</exception>
    public static IFontMapper Mapper => string.Equals(FontMaps.Mapper, FontMappers.OpenType, StringComparison.OrdinalIgnoreCase) ? OpenTypeMapper
        : throw new NotSupportedException($"The font mapper '{FontMaps.Mapper}' is not registered (Idrak.Imaging's: {FontMappers.OpenType}).");

    /// <summary>
    /// <paramref name="face"/> made usable by the first of <paramref name="maps"/>, then of <see cref="LibraryMaps"/> while
    /// <see cref="FontMaps.Builtin"/>, that fits it (each map's detection); the face itself when none fits.
    /// </summary>
    public static IFontFace Map(IFontFace face, IReadOnlyList<FontMap>? maps = null)
    {
        ArgumentNullException.ThrowIfNull(face);
        var drawing = FontMaps.Drawing;
        IFontMapper? mapper = null;
        foreach (var map in maps ?? [])
        {
            mapper ??= Mapper;
            if (mapper.Map(face, map, detect: true, drawing) is { } mapped)
            {
                return mapped;
            }
        }

        if (FontMaps.Builtin)
        {
            foreach (var map in LibraryMaps)
            {
                mapper ??= Mapper;
                if (mapper.Map(face, map, detect: true, drawing) is { } mapped)
                {
                    return mapped;
                }
            }
        }

        return face;
    }

    /// <summary>Each of <paramref name="faces"/> through <see cref="Map(IFontFace, IReadOnlyList{FontMap}?)"/>; the same list when no face changed.</summary>
    public static IReadOnlyList<IFontFace> Map(IReadOnlyList<IFontFace> faces, IReadOnlyList<FontMap>? maps = null)
    {
        ArgumentNullException.ThrowIfNull(faces);
        IFontFace[]? changed = null;
        for (int i = 0; i < faces.Count; i++)
        {
            var face = Map(faces[i], maps);
            if (!ReferenceEquals(face, faces[i]))
            {
                changed ??= [.. faces];
                changed[i] = face;
            }
        }

        return changed ?? faces;
    }

    /// <summary><paramref name="face"/> made usable by <paramref name="map"/>, given for it (no detection).</summary>
    /// <exception cref="InvalidDataException">None of the map's letters is in the font.</exception>
    public static IFontFace Map(IFontFace face, FontMap map)
    {
        ArgumentNullException.ThrowIfNull(face);
        ArgumentNullException.ThrowIfNull(map);
        return Mapper.Map(face, map, detect: false, FontMaps.Drawing)
            ?? throw new InvalidDataException($"{map.Source}: none of the map's {map.Letters.Count} letters is in the font {face.Family} {face.Style}.");
    }

    /// <summary>
    /// The faces of a font file held in memory (kept by the faces, not copied), read by the first of <paramref name="formats"/>
    /// (null: <see cref="Formats"/>) that takes its first bytes, each mapped by the first of <paramref name="maps"/>, then of
    /// <see cref="LibraryMaps"/>, that fits it.
    /// </summary>
    /// <exception cref="InvalidDataException">None of the formats takes the file, or it is damaged.</exception>
    public static IReadOnlyList<IFontFace> Read(ReadOnlyMemory<byte> file, string name, IReadOnlyList<IFontFormat>? formats = null, IReadOnlyList<FontMap>? maps = null) =>
        Map(ReadFaces(file, name, formats), maps);

    // The faces as the first format that takes the file reads them, no map applied.
    private static IReadOnlyList<IFontFace> ReadFaces(ReadOnlyMemory<byte> file, string name, IReadOnlyList<IFontFormat>? formats)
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

    /// <summary>
    /// The faces of the font file at <paramref name="path"/>, mapped: by the map beside it (FONT.map.json) when there is one
    /// and <see cref="FontMaps.Sidecars"/>, else as <see cref="Map(IReadOnlyList{IFontFace}, IReadOnlyList{FontMap}?)"/>
    /// matches them.
    /// </summary>
    /// <exception cref="InvalidDataException">None of the formats takes the file, it is damaged, or the map beside it is not valid or fits none of its faces.</exception>
    public static IReadOnlyList<IFontFace> Read(string path, IReadOnlyList<IFontFormat>? formats = null, IReadOnlyList<FontMap>? maps = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        var faces = ReadFaces(File.ReadAllBytes(path), Path.GetFileNameWithoutExtension(path), formats);
        string sidecar = FontMaps.SidecarOf(path);
        if (!FontMaps.Sidecars || !File.Exists(sidecar))
        {
            return Map(faces, maps);
        }

        var map = FontMap.Read(sidecar);
        return [.. faces.Select(f => Map(f, map))];
    }

    /// <summary>
    /// The faces of every font file under <paramref name="folder"/> (and its subfolders) whose extension one of
    /// <paramref name="formats"/> (null: <see cref="Formats"/>) lists, case ignored, in path order, each file read and mapped
    /// as <see cref="Read(string, IReadOnlyList{IFontFormat}?, IReadOnlyList{FontMap}?)"/> reads it.
    /// </summary>
    /// <exception cref="InvalidDataException">A file with such an extension that none of the formats takes, a damaged one, or a map beside one that is not valid.</exception>
    public static IReadOnlyList<IFontFace> ReadFolder(string folder, IReadOnlyList<IFontFormat>? formats = null, IReadOnlyList<FontMap>? maps = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(folder);
        formats ??= Formats;
        var faces = new List<IFontFace>();
        foreach (string path in Directory.EnumerateFiles(folder, "*", SearchOption.AllDirectories).Order(StringComparer.Ordinal))
        {
            if (Listed(formats, Path.GetExtension(path)))
            {
                faces.AddRange(Read(path, formats, maps));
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

    // Idrak.Imaging's maps, from its resources: the last in name order first (as they were tried before: the newest first).
    private static IReadOnlyList<FontMap> ReadLibraryMaps()
    {
        const string prefix = "Idrak.Imaging.font-maps.";
        var assembly = typeof(FontFiles).Assembly;
        var maps = new List<FontMap>();
        foreach (string name in assembly.GetManifestResourceNames().Where(n => n.StartsWith(prefix, StringComparison.Ordinal)).OrderDescending(StringComparer.Ordinal))
        {
            using var stream = assembly.GetManifestResourceStream(name)!;
            var bytes = new byte[stream.Length];
            stream.ReadExactly(bytes);
            maps.Add(FontMap.Parse(bytes, "Idrak.Imaging/" + name[prefix.Length..]));
        }

        return maps.AsReadOnly();
    }
}
