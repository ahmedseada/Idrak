// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using System.Text;

namespace Idrak.Imaging;

/// <summary>
/// A font's name taken apart: its family (letters and digits alone, in lower case, without the words of its style and the
/// marks foundries add) and whether it says bold or italic. "TimesNewRomanPS-BoldItalicMT", "Times New Roman,Bold" and the
/// family "Times New Roman" give the same family.
/// </summary>
internal readonly record struct FontNameParts(string Key, string Family, bool Bold, bool Italic)
{
    // Words a name may end with that are no part of the family, the longer first.
    private static readonly string[] Endings =
        ["bolditalicmt", "boldoblique", "bolditalic", "italicmt", "regular", "oblique", "boldmt", "italic", "normal", "psmt", "bold", "mt", "ps"];

    // Fonts made to one another's widths, by family: any of a line stands in for any other with the text's lines kept. The
    // first line is the plain sans, the second the plain serif, the third the plain typewriter face.
    private static readonly string[][] SameWidths =
    [
        ["arial", "helvetica", "liberationsans", "arimo", "nimbussans", "nimbussansl", "nimbussanl", "texgyreheros", "freesans", "helveticaneue", "albany"],
        ["timesnewroman", "times", "timesroman", "liberationserif", "tinos", "nimbusroman", "nimbusromanno9l", "texgyretermes", "freeserif", "thorndale"],
        ["couriernew", "courier", "liberationmono", "cousine", "nimbusmono", "nimbusmonops", "nimbusmonol", "texgyrecursor", "freemono", "cumberland"],
        ["arialnarrow", "helveticanarrow", "liberationsansnarrow", "nimbussansnarrow", "texgyreheroscn"],
        ["calibri", "carlito"],
        ["cambria", "caladea"],
        ["georgia", "gelasio"],
        ["palatinolinotype", "palatino", "bookantiqua", "texgyrepagella", "p052", "urwpalladiol"],
        ["bookmanoldstyle", "bookman", "itcbookman", "texgyrebonum", "urwbookman", "urwbookmanl"],
        ["centuryschoolbook", "newcenturyschlbk", "newcenturyschoolbook", "texgyreschola", "c059", "centuryschoolbookl"],
        ["centurygothic", "avantgarde", "itcavantgardegothic", "texgyreadventor", "urwgothic", "urwgothicl"],
        ["verdana", "dejavusans", "bitstreamverasans"],
        ["symbol", "standardsymbolsps", "standardsymbolsl", "symbolneu"],
        ["zapfdingbats", "itczapfdingbats", "dingbats", "d050000l"],
    ];

    /// <summary>The plain faces' lines in <see cref="WidthGroup"/>: sans, serif, typewriter.</summary>
    public const int Sans = 0, Serif = 1, Typewriter = 2;

    private static readonly Dictionary<string, int> Groups = SameWidths.SelectMany((line, i) => line.Select(name => (name, i))).ToDictionary(p => p.name, p => p.i, StringComparer.Ordinal);

    public static FontNameParts Of(string? name)
    {
        string bare = DocumentFont.Bare(name), key = KeyOf(bare);
        string family = key;
        for (bool cut = true; cut;)
        {
            cut = false;
            foreach (string ending in Endings)
            {
                if (family.Length > ending.Length + 2 && family.EndsWith(ending, StringComparison.Ordinal))
                {
                    (family, cut) = (family[..^ending.Length], true);
                    break;
                }
            }
        }

        return new FontNameParts(key, family, key.Contains("bold", StringComparison.Ordinal) || key.EndsWith("black", StringComparison.Ordinal) || key.EndsWith("heavy", StringComparison.Ordinal),
            key.Contains("italic", StringComparison.Ordinal) || key.Contains("oblique", StringComparison.Ordinal));
    }

    /// <summary>The line of fonts made to one width the family is of, or -1.</summary>
    public static int WidthGroup(string family) => Groups.TryGetValue(family, out int group) ? group : -1;

    /// <summary>A name's letters and digits, in lower case.</summary>
    public static string KeyOf(string name)
    {
        Span<char> buffer = stackalloc char[Math.Min(name.Length, 256)];
        int n = 0;
        foreach (char c in name.AsSpan(0, buffer.Length))
        {
            if (char.IsLetterOrDigit(c))
            {
                buffer[n++] = char.ToLowerInvariant(c);
            }
        }

        return new string(buffer[..n]);
    }
}

/// <summary>
/// One font of a folder: what its file says of it (its names, weight, slant, whether it is of fixed pitch, has serifs or
/// holds signs), read from its headers alone, and its characters and face, each read when first asked.
/// </summary>
internal sealed class FontEntry
{
    private readonly Lazy<(int First, int Last)[]> _characters;
    private readonly Lazy<IFontFace?> _face;
    private readonly bool _mayBeMapped;

    private FontEntry(string path, int index, FontNameParts[] names, Func<(int, int)[]> characters, bool mayBeMapped)
    {
        (Path, Index, Names, _mayBeMapped) = (path, index, names, mayBeMapped);
        _characters = new Lazy<(int, int)[]>(characters, LazyThreadSafetyMode.ExecutionAndPublication);
        _face = new Lazy<IFontFace?>(Load, LazyThreadSafetyMode.ExecutionAndPublication);
    }

    public string Path { get; }

    /// <summary>Its place among its file's fonts.</summary>
    public int Index { get; }

    /// <summary>Its names taken apart: its PostScript name, full name, family and style.</summary>
    public FontNameParts[] Names { get; }

    public int Weight { get; private init; } = 400;

    public bool Italic { get; private init; }

    public bool FixedPitch { get; private init; }

    /// <summary>Whether its letters have serifs; null when the file does not say.</summary>
    public bool? Serif { get; private init; }

    /// <summary>Whether it is like handwriting.</summary>
    public bool Script { get; private init; }

    /// <summary>Whether its characters are signs of its own (a symbol character map alone).</summary>
    public bool Symbol { get; private init; }

    /// <summary>The font as a face, read when first asked; null when it cannot be (<see cref="Problem"/>).</summary>
    public IFontFace? Face => _face.Value;

    /// <summary>Why the face cannot be read, or null.</summary>
    public string? Problem { get; private set; }

    /// <summary>Whether it has the character <paramref name="codePoint"/>.</summary>
    public bool Has(int codePoint)
    {
        var ranges = _characters.Value;
        int lo = 0, hi = ranges.Length - 1;
        while (lo <= hi)
        {
            int mid = (lo + hi) >>> 1;
            if (codePoint < ranges[mid].First)
            {
                hi = mid - 1;
            }
            else if (codePoint > ranges[mid].Last)
            {
                lo = mid + 1;
            }
            else
            {
                return !_mayBeMapped || Face is { } mapped && mapped.Glyph(codePoint) > 0;
            }
        }

        // A font map may give a font of an older layout characters its own map lacks.
        return _mayBeMapped && Face is { } face && face.Glyph(codePoint) > 0;
    }

    // The face as FontFormats reads it (its maps applied), or, for a file with no Unicode character map, as a document's
    // program is read.
    private IFontFace? Load()
    {
        try
        {
            var faces = FontFormats.Read(Path);
            return Index < faces.Count ? faces[Index] : null;
        }
        catch (Exception e) when (Unreadable(e))
        {
            Problem = e.Message;
        }

        try
        {
            var faces = FontFormats.ReadEmbedded(File.ReadAllBytes(Path), System.IO.Path.GetFileNameWithoutExtension(Path));
            Problem = null;
            return Index < faces.Count ? faces[Index] : null;
        }
        catch (Exception e) when (Unreadable(e))
        {
            return null;
        }
    }

    internal static bool Unreadable(Exception e) => e is IOException or UnauthorizedAccessException or InvalidDataException or NotSupportedException or ArgumentException or IndexOutOfRangeException;

    /// <summary>The fonts of the file <paramref name="path"/>: from its headers for an OpenType file (<paramref name="mapped"/>: whether a font map may apply to it), else read whole.</summary>
    /// <exception cref="InvalidDataException">The file holds no font its format can read.</exception>
    public static List<FontEntry> Read(string path, bool mapped)
    {
        using var file = File.OpenHandle(path);
        long length = RandomAccess.GetLength(file);
        Span<byte> start = stackalloc byte[12];
        if (RandomAccess.Read(file, start, 0) < 12)
        {
            throw new InvalidDataException($"{path}: {length} bytes, too short for a font.");
        }

        uint tag = BinaryPrimitives.ReadUInt32BigEndian(start);
        var entries = new List<FontEntry>();
        if (tag == 0x74746366)                                                  // "ttcf": a collection
        {
            int fonts = (int)Math.Min(BinaryPrimitives.ReadUInt32BigEndian(start[8..]), 256);
            byte[] offsets = Bytes(file, 12, 4 * fonts);
            for (int i = 0; 4 * i + 4 <= offsets.Length; i++)
            {
                entries.Add(OpenType(file, path, BinaryPrimitives.ReadUInt32BigEndian(offsets.AsSpan(4 * i)), i, mapped));
            }
        }
        else if (tag is 0x00010000 or 0x74727565 or 0x4F54544F)                 // TrueType, "true", "OTTO"
        {
            entries.Add(OpenType(file, path, 0, 0, mapped));
        }
        else
        {
            foreach (var face in FontFormats.Read(path))
            {
                entries.Add(Whole(path, entries.Count, face));
            }
        }

        return entries;
    }

    // A font of another format, read whole: its look from its names.
    private static FontEntry Whole(string path, int index, IFontFace face)
    {
        var names = new[] { FontNameParts.Of(face.Family + " " + face.Style), FontNameParts.Of(face.Family) };
        return new FontEntry(path, index, names, () => [], mayBeMapped: true) { Weight = names[0].Bold ? 700 : 400, Italic = names[0].Italic };
    }

    private static FontEntry OpenType(Microsoft.Win32.SafeHandles.SafeFileHandle file, string path, long offset, int index, bool mapped)
    {
        byte[] header = Bytes(file, offset, 12);
        int count = header.Length == 12 ? BinaryPrimitives.ReadUInt16BigEndian(header.AsSpan(4)) : 0;
        byte[] directory = Bytes(file, offset + 12, 16 * count);
        (long At, int Length) Table(uint tag)
        {
            for (int i = 0; 16 * i + 16 <= directory.Length; i++)
            {
                var record = directory.AsSpan(16 * i, 16);
                if (BinaryPrimitives.ReadUInt32BigEndian(record) == tag)
                {
                    return (BinaryPrimitives.ReadUInt32BigEndian(record[8..]), (int)Math.Min(BinaryPrimitives.ReadUInt32BigEndian(record[12..]), int.MaxValue));
                }
            }

            return default;
        }

        byte[] Read(uint tag, int most = 1 << 24)
        {
            var (at, size) = Table(tag);
            return size == 0 ? [] : Bytes(file, at, Math.Min(size, most));
        }

        const uint Name = 0x6E616D65, Os2 = 0x4F532F32, Post = 0x706F7374, Head = 0x68656164, Cmap = 0x636D6170, Gsub = 0x47535542;
        var (family, style, full, postScript) = NameStrings(Read(Name));
        string fallback = System.IO.Path.GetFileNameWithoutExtension(path);
        var names = new List<FontNameParts>(3);
        foreach (string name in (string[])[postScript, full, $"{(family.Length > 0 ? family : fallback)} {style}"])
        {
            if (name.Length > 1)
            {
                names.Add(FontNameParts.Of(name));
            }
        }

        byte[] os2 = Read(Os2), post = Read(Post, 32), head = Read(Head, 54), maps = Read(Cmap, 4 + 8 * 64);
        int weight = os2.Length >= 6 ? BinaryPrimitives.ReadUInt16BigEndian(os2.AsSpan(4)) : 0;
        int familyClass = os2.Length >= 32 ? os2[30] : 0;                       // sFamilyClass's class
        var panose = os2.Length >= 42 ? os2.AsSpan(32, 10) : default;
        int selection = os2.Length >= 64 ? BinaryPrimitives.ReadUInt16BigEndian(os2.AsSpan(62)) : 0, macStyle = head.Length >= 46 ? BinaryPrimitives.ReadUInt16BigEndian(head.AsSpan(44)) : 0;
        bool bold = (selection & 0x20) != 0 || (macStyle & 1) != 0 || names.Any(n => n.Bold);
        bool? serif = !panose.IsEmpty && panose[0] == 2 && panose[1] >= 2 ? panose[1] <= 10 : familyClass is >= 1 and <= 7 ? true : familyClass == 8 ? false : null;
        return new FontEntry(path, index, [.. names], () => Ranges(path, Table(Cmap)), mapped && Table(Gsub).Length == 0 || FontMaps.Sidecars && File.Exists(FontMaps.SidecarOf(path)))
        {
            Weight = weight is >= 100 and <= 1000 ? (bold ? Math.Max(weight, 600) : weight) : bold ? 700 : 400,
            Italic = (selection & 0x201) != 0 || (macStyle & 2) != 0 || names.Any(n => n.Italic),
            FixedPitch = post.Length >= 16 && BinaryPrimitives.ReadUInt32BigEndian(post.AsSpan(12)) != 0 || (!panose.IsEmpty && panose[0] == 2 && panose[3] == 9),
            Serif = serif,
            Script = familyClass == 10 || (!panose.IsEmpty && panose[0] == 3),
            Symbol = SymbolOnly(maps),
        };
    }

    private static byte[] Bytes(Microsoft.Win32.SafeHandles.SafeFileHandle file, long at, int length)
    {
        long there = RandomAccess.GetLength(file) - at;
        if (at < 0 || length <= 0 || there <= 0)
        {
            return [];
        }

        byte[] bytes = new byte[Math.Min(length, there)];
        int read = 0;
        while (read < bytes.Length && RandomAccess.Read(file, bytes.AsSpan(read), at + read) is > 0 and var n)
        {
            read += n;
        }

        return read == bytes.Length ? bytes : bytes[..read];
    }

    // The family, style, full and PostScript names (the English ones for Windows preferred, then any).
    private static (string Family, string Style, string Full, string PostScript) NameStrings(ReadOnlySpan<byte> name)
    {
        Span<int> ranks = stackalloc int[7];
        string[] found = ["", "", "", "", "", "", ""];
        int count = name.Length >= 6 ? BinaryPrimitives.ReadUInt16BigEndian(name[2..]) : 0, strings = count > 0 ? BinaryPrimitives.ReadUInt16BigEndian(name[4..]) : 0;
        for (int i = 0; i < count && 6 + 12 * i + 12 <= name.Length; i++)
        {
            var record = name.Slice(6 + 12 * i, 12);
            int platform = BinaryPrimitives.ReadUInt16BigEndian(record), language = BinaryPrimitives.ReadUInt16BigEndian(record[4..]), id = BinaryPrimitives.ReadUInt16BigEndian(record[6..]);
            int length = BinaryPrimitives.ReadUInt16BigEndian(record[8..]), at = strings + BinaryPrimitives.ReadUInt16BigEndian(record[10..]);
            int rank = platform == 3 && language == 0x409 ? 3 : platform == 1 && language == 0 ? 2 : 1;
            if (id is 1 or 2 or 4 or 6 && rank > ranks[id] && length > 0 && at + length <= name.Length)
            {
                ranks[id] = rank;
                found[id] = (platform == 1 ? Encoding.Latin1 : Encoding.BigEndianUnicode).GetString(name.Slice(at, length)).TrimEnd('\0');
            }
        }

        return (found[1], found[2], found[4], found[6]);
    }

    private static bool SymbolOnly(ReadOnlySpan<byte> cmap)
    {
        int tables = cmap.Length >= 4 ? BinaryPrimitives.ReadUInt16BigEndian(cmap[2..]) : 0;
        bool symbol = false;
        for (int i = 0; i < tables && 4 + 8 * i + 8 <= cmap.Length; i++)
        {
            int platform = BinaryPrimitives.ReadUInt16BigEndian(cmap[(4 + 8 * i)..]), encoding = BinaryPrimitives.ReadUInt16BigEndian(cmap[(6 + 8 * i)..]);
            if (platform == 0 || (platform == 3 && encoding is 1 or 10))
            {
                return false;
            }

            symbol |= platform == 3 && encoding == 0;
        }

        return symbol;
    }

    // The code points the font's Unicode character map covers, as ranges in order (a range of a map that sends some of its
    // codes nowhere is given whole: the face itself is asked before a character is drawn).
    private static (int, int)[] Ranges(string path, (long At, int Length) table)
    {
        byte[] bytes;
        try
        {
            using var file = File.OpenHandle(path);
            bytes = Bytes(file, table.At, table.Length);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return [];
        }

        var cmap = bytes.AsSpan();
        int tables = cmap.Length >= 4 ? BinaryPrimitives.ReadUInt16BigEndian(cmap[2..]) : 0, best = -1, bestFormat = 0;
        for (int i = 0; i < tables && 4 + 8 * i + 8 <= cmap.Length; i++)
        {
            int platform = BinaryPrimitives.ReadUInt16BigEndian(cmap[(4 + 8 * i)..]), encoding = BinaryPrimitives.ReadUInt16BigEndian(cmap[(6 + 8 * i)..]);
            long at = BinaryPrimitives.ReadUInt32BigEndian(cmap[(8 + 8 * i)..]);
            if (at + 16 > cmap.Length || !(platform == 0 || (platform == 3 && encoding is 0 or 1 or 10)))
            {
                continue;
            }

            int format = BinaryPrimitives.ReadUInt16BigEndian(cmap[(int)at..]);
            if (format is 4 or 12 && format > bestFormat)
            {
                (best, bestFormat) = ((int)at, format);
            }
        }

        if (best < 0)
        {
            return [];
        }

        var t = cmap[best..];
        var ranges = new List<(int, int)>();
        if (bestFormat == 12)
        {
            long groups = BinaryPrimitives.ReadUInt32BigEndian(t[12..]);
            for (int i = 0; i < groups && 16 + 12 * i + 12 <= t.Length; i++)
            {
                uint first = BinaryPrimitives.ReadUInt32BigEndian(t[(16 + 12 * i)..]), last = BinaryPrimitives.ReadUInt32BigEndian(t[(20 + 12 * i)..]);
                if (first <= last && first <= 0x10FFFF)
                {
                    ranges.Add(((int)first, (int)Math.Min(last, 0x10FFFF)));
                }
            }
        }
        else
        {
            int segments = BinaryPrimitives.ReadUInt16BigEndian(t[6..]) / 2;
            for (int i = 0; i < segments && 16 + 2 * segments + 2 * i + 2 <= t.Length; i++)
            {
                int last = BinaryPrimitives.ReadUInt16BigEndian(t[(14 + 2 * i)..]), first = BinaryPrimitives.ReadUInt16BigEndian(t[(16 + 2 * segments + 2 * i)..]);
                if (first <= last && first != 0xFFFF)
                {
                    ranges.Add((first, last));
                }
            }
        }

        ranges.Sort();
        return [.. ranges];
    }
}

/// <summary>The fonts of a folder of font files (and its subfolders), in path order, their headers read once a process.</summary>
internal sealed class FontLibrary
{
    private static readonly ConcurrentDictionary<string, Lazy<FontLibrary>> Folders = new(StringComparer.Ordinal);

    private FontLibrary(List<FontEntry> entries, List<string> unread) => (Entries, _unread) = (entries, unread);

    private readonly List<string> _unread;

    public IReadOnlyList<FontEntry> Entries { get; }

    /// <summary>The files that cannot be read, each with why.</summary>
    public IReadOnlyList<string> Unread => [.. _unread.Concat(Entries.Where(e => e.Problem is not null).Select(e => e.Problem!)).Distinct()];

    public static FontLibrary Of(string folder) =>
        Folders.GetOrAdd(System.IO.Path.GetFullPath(folder), static f => new Lazy<FontLibrary>(() => Read(f), LazyThreadSafetyMode.ExecutionAndPublication)).Value;

    private static FontLibrary Read(string folder)
    {
        var unread = new List<string>();
        var entries = new List<FontEntry>();
        if (!Directory.Exists(folder))
        {
            return new FontLibrary(entries, [$"{folder}: no such folder"]);
        }

        // The maps of older layouts are looked for in the fonts someone gives; a machine's own fonts are taken as they are.
        bool mapped = FontMaps.Names.Count > 0 && !DocumentFontMatchers.MachineFolders.Contains(folder, StringComparer.OrdinalIgnoreCase);
        var extensions = FontFormats.Extensions;
        var options = new EnumerationOptions { RecurseSubdirectories = true, IgnoreInaccessible = true };
        string[] files = [.. Directory.EnumerateFiles(folder, "*", options).Where(p => extensions.Contains(System.IO.Path.GetExtension(p).ToLowerInvariant())).Order(StringComparer.Ordinal)];
        var read = new (List<FontEntry>? Entries, string? Problem)[files.Length];
        Parallel.For(0, files.Length, ComputeResources.ParallelOptions, i =>
        {
            try
            {
                read[i] = (FontEntry.Read(files[i], mapped), null);
            }
            catch (Exception e) when (FontEntry.Unreadable(e))
            {
                read[i] = (null, e.Message);
            }
        });
        foreach (var (found, problem) in read)
        {
            entries.AddRange(found ?? []);
            if (problem is not null)
            {
                unread.Add(problem);
            }
        }

        return new FontLibrary(entries, unread);
    }
}

/// <summary>
/// "likeness" (<see cref="DocumentFontMatchers.Likeness"/>): the font of the same name and style; else one of the same
/// family; else one made to the same widths; else the plain face of its kind (fixed pitch, serifs or none) and any other
/// by its look, of those that have the text's characters. Weight and slant are matched within each. The first that has at
/// least half of the characters is taken (the rest are asked for on their own), or, when none has, the one that has the
/// most. Equal ones are taken in path order, so the choice is the same everywhere.
/// </summary>
internal sealed class LikenessFontMatcher : IDocumentFontMatcher
{
    private enum Tier : byte
    {
        SameFont,       // its name and style
        SameFamily,     // its family, another style
        SameWidths,     // a font made to its widths
        Look,           // like it, or not
    }

    private readonly record struct Ranked(FontEntry Entry, Tier Tier, int Score);

    // Each font's ranking of the folders it was asked with, a list of folders each (a document's fonts live as long as the document).
    private static readonly ConditionalWeakTable<DocumentFont, ConcurrentDictionary<string, Ranked[]>> Rankings = [];

    public string Name => DocumentFontMatchers.Likeness;

    public string Summary => "the font of the name, else of its family, else made to its widths, else like it (pitch, serifs, weight, slant), of those that have the characters";

    public IReadOnlyList<string> Unread(IReadOnlyList<string> folders) => [.. folders.SelectMany(f => FontLibrary.Of(f).Unread)];

    public DocumentStandIn? Match(DocumentStandInRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        var ranking = Ranking(request.Font, request.Folders);
        Span<int> characters = request.Text.Length <= 256 ? stackalloc int[256] : new int[request.Text.Length];
        characters = characters[..Characters(request.Text, characters)];
        Ranked? best = null, first = null;
        int most = 0;
        foreach (var ranked in ranking)
        {
            if (request.SameFontOnly && ranked.Tier != Tier.SameFont)
            {
                break;                                                         // the ranking begins with the font itself
            }

            // The font itself, of signs only it knows (its codes are its own), or asked for with no characters.
            if (ranked.Tier == Tier.SameFont && (ranked.Entry.Symbol || characters.IsEmpty) && ranked.Entry.Face is { } own)
            {
                return new DocumentStandIn(own, true);
            }

            if (characters.IsEmpty)
            {
                break;
            }

            if (request.ToComplete && first is null && !ranked.Entry.Symbol && ranked.Entry.Face is not null)
            {
                first = ranked;
            }

            int has = 0;
            foreach (int c in characters)
            {
                has += ranked.Entry.Has(c) ? 1 : 0;
            }

            if (has <= most || ranked.Entry.Face is null)
            {
                continue;
            }

            (best, most) = (ranked, has);
            if (2 * has >= characters.Length)
            {
                break;
            }
        }

        return (best ?? first) is { } found ? new DocumentStandIn(found.Entry.Face!, found.Tier == Tier.SameFont) { Why = Why(found.Tier) } : null;
    }

    private static string Why(Tier tier) => tier switch
    {
        Tier.SameFont => "",
        Tier.SameFamily => "its family in another style",
        Tier.SameWidths => "made to its widths",
        _ => "the most like it",
    };

    // The distinct characters of the text a face must have a glyph of.
    private static int Characters(string text, Span<int> characters)
    {
        int n = 0;
        foreach (var rune in text.EnumerateRunes())
        {
            int c = rune.Value;
            if (!Rune.IsWhiteSpace(rune) && !Rune.IsControl(rune) && c != 0xFFFD && !UnicodeText.IsDefaultIgnorable(c) && !characters[..n].Contains(c))
            {
                characters[n++] = c;
            }
        }

        return n;
    }

    private static Ranked[] Ranking(DocumentFont font, IReadOnlyList<string> folders)
    {
        string key = string.Join('\n', folders);
        var rankings = Rankings.GetValue(font, static _ => new ConcurrentDictionary<string, Ranked[]>(StringComparer.Ordinal));
        if (rankings.TryGetValue(key, out var known))
        {
            return known;
        }

        var name = FontNameParts.Of(font.Name);
        var family = font.Family is { Length: > 0 } given ? FontNameParts.Of(given).Family : null;
        bool bold = name.Bold || font.Weight >= 600, italic = name.Italic || font.Italic;
        int group = FontNameParts.WidthGroup(name.Family) is >= 0 and var own ? own : family is null ? -1 : FontNameParts.WidthGroup(family);
        var (pitch, serif) = Look(font, name.Family, group);
        var ranked = new List<Ranked>();
        foreach (string folder in folders)
        {
            foreach (var entry in FontLibrary.Of(folder).Entries)
            {
                bool heavy = entry.Weight >= 600;
                int style = (heavy == bold ? 0 : 4) + (entry.Italic == italic ? 0 : 2);
                var tier = Tier.Look;
                int score = 0;
                foreach (var candidate in entry.Names)
                {
                    var found = name.Key.Length == 0 ? Tier.Look
                        : candidate.Key == name.Key || (candidate.Family == name.Family && style == 0) ? Tier.SameFont
                        : candidate.Family == name.Family || candidate.Family == family ? Tier.SameFamily
                        : group >= 0 && FontNameParts.WidthGroup(candidate.Family) == group ? Tier.SameWidths
                        : Tier.Look;
                    tier = found < tier ? found : tier;
                }

                if (tier == Tier.Look)
                {
                    // The plain faces of the kind first, then the look; fonts of signs last.
                    int plain = pitch ? FontNameParts.Typewriter : serif ? FontNameParts.Serif : FontNameParts.Sans;
                    bool isPlain = entry.Names.Any(n => FontNameParts.WidthGroup(n.Family) == plain);
                    score = (isPlain ? 0 : 8) + (entry.FixedPitch == pitch ? 0 : 32) + (entry.Serif == serif ? 0 : entry.Serif is null ? 8 : 16) + (entry.Script == (font.Script ?? false) ? 0 : 16) + (entry.Symbol ? 1024 : 0);
                }

                // The nearest weight breaks a tie of style: a regular before a light, a bold before a black.
                ranked.Add(new Ranked(entry, tier, (score + style) * 1024 + Math.Min(1023, Math.Abs(entry.Weight - (font.Weight > 0 ? font.Weight : bold ? 700 : 400)))));
            }
        }

        // A stable order: tier, score, then folder and path order.
        return rankings.GetOrAdd(key, (Ranked[])[.. ranked.OrderBy(r => r.Tier).ThenBy(r => r.Score)]);
    }

    // Whether the font is of fixed pitch, and whether it has serifs: as the document says, else as its family or its name tells.
    private static (bool FixedPitch, bool Serif) Look(DocumentFont font, string family, int group)
    {
        bool typewriter = group == FontNameParts.Typewriter || family.Contains("mono", StringComparison.Ordinal) || family.Contains("courier", StringComparison.Ordinal)
                          || family.Contains("typewriter", StringComparison.Ordinal) || family.Contains("consol", StringComparison.Ordinal);
        bool sans = group == FontNameParts.Sans || family.Contains("sans", StringComparison.Ordinal) || family.Contains("gothic", StringComparison.Ordinal) || family.Contains("arial", StringComparison.Ordinal);
        bool serif = group == FontNameParts.Serif || family.Contains("times", StringComparison.Ordinal) || family.Contains("roman", StringComparison.Ordinal)
                     || (family.Contains("serif", StringComparison.Ordinal) && !sans);
        return (typewriter || font.FixedPitch == true, !sans && (serif || font.Serif == true));
    }
}
