// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.IO.Compression;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.Json.Serialization.Metadata;
using Idrak.Text.Abstractions;

namespace Idrak.Text;

// The records of a data file: JSON Lines (one object per non-empty line) or a JSON array of objects (LlamaFactory's
// train.json), streamed one record at a time either way, each with where it is for messages ("train.json, record 12").
internal static class TuningRecords
{
    // JsonNode's own converter, with no reflection (the package is trimmed and AOT-compiled).
    private static readonly JsonTypeInfo<JsonNode> NodeInfo = JsonMetadataServices.CreateValueInfo<JsonNode>(
        new JsonSerializerOptions { TypeInfoResolver = JsonTypeInfoResolver.Combine() }, JsonMetadataServices.JsonNodeConverter);

    public static IEnumerable<(JsonObject Record, string Where)> Read(string path)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        if (!File.Exists(path))
        {
            throw new FileNotFoundException($"Tuning data file not found: {path}", path);
        }

        return IsArray(path) ? FromArray(path) : FromLines(path);
    }

    // A record's place for messages, with its "id" when it has one.
    public static string Where(string at, JsonObject record) =>
        record["id"] is JsonValue id && id.GetValueKind() is JsonValueKind.String or JsonValueKind.Number ? $"{at} (id {id.ToJsonString().Trim('"')})" : at;

    // Whether the file's first character that is not white space (after a byte order mark) opens an array.
    private static bool IsArray(string path)
    {
        using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 4096);
        using var reader = new StreamReader(stream, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true);
        int c;
        while ((c = reader.Read()) >= 0 && char.IsWhiteSpace((char)c))
        {
        }

        return c == '[';
    }

    private static IEnumerable<(JsonObject, string)> FromLines(string path)
    {
        foreach (var (node, number) in JsonLines.Read(path))
        {
            if (node is not JsonObject record)
            {
                var notObject = new InvalidDataException("the line is not a JSON object");
                throw new InvalidDataException($"{path}, line {number}: {notObject.Message}", notObject);
            }

            yield return (record, Where($"{path}, line {number}", record));
        }
    }

    private static IEnumerable<(JsonObject, string)> FromArray(string path)
    {
        using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 16, FileOptions.SequentialScan);
        using var items = JsonSerializer.DeserializeAsyncEnumerable(stream, NodeInfo).ToBlockingEnumerable().GetEnumerator();
        for (int number = 1; ; number++)
        {
            JsonNode? item;
            try
            {
                if (!items.MoveNext())
                {
                    yield break;
                }

                item = items.Current;
            }
            catch (JsonException ex)
            {
                throw new InvalidDataException($"{path}, record {number}: not valid JSON ({ex.Message})", ex);
            }

            if (item is not JsonObject record)
            {
                throw new InvalidDataException($"{path}, record {number}: a record is a JSON object, not {item?.ToJsonString() ?? "null"}.");
            }

            yield return (record, Where($"{path}, record {number}", record));
        }
    }
}

// The values of a JSON Lines file, each with its line number: the file read as UTF-8 bytes in blocks into one pooled
// buffer, each line parsed from its bytes (no string per line). Lines are numbered and blank ones skipped as
// File.ReadLines and string.IsNullOrWhiteSpace do (a line ends at "\n", "\r\n" or "\r"; a UTF-8 byte order mark is
// skipped); a line that is not valid UTF-8, or starts with white space beyond ASCII's, is decoded as File.ReadLines
// decodes it, and a file with a UTF-16 or UTF-32 byte order mark is read through File.ReadLines. A line that is not
// valid JSON throws InvalidDataException("{path}, line {number}: ...") over the JsonException.
internal static class JsonLines
{
    private static readonly SearchValues<byte> LineEnds = SearchValues.Create("\r\n"u8);
    private static readonly SearchValues<byte> AsciiWhiteSpace = SearchValues.Create("\t\n\v\f\r "u8);

    public static IEnumerable<(JsonNode? Node, int Line)> Read(string path)
    {
        using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1, FileOptions.SequentialScan);
        int skip = ByteOrderMark(stream);
        if (skip < 0)
        {
            foreach (var line in FromText(path))
            {
                yield return line;
            }

            yield break;
        }

        stream.Position = skip;
        byte[] buffer = ArrayPool<byte>.Shared.Rent(1 << 16);
        int start = 0, filled = 0, number = 0;
        bool end = false;
        try
        {
            while (true)
            {
                if (NextLine(buffer.AsSpan(start, filled - start), end, out int length, out int next))
                {
                    number++;
                    var node = Parse(buffer.AsSpan(start, length), path, number, out bool blank);
                    start += next;
                    if (!blank)
                    {
                        yield return (node, number);
                    }

                    continue;
                }

                if (end)
                {
                    yield break;
                }

                // The unfinished line moves to the front (into a larger buffer when it fills this one), then more is read.
                if (start == 0 && filled == buffer.Length)
                {
                    byte[] larger = ArrayPool<byte>.Shared.Rent(buffer.Length * 2);
                    buffer.AsSpan(0, filled).CopyTo(larger);
                    ArrayPool<byte>.Shared.Return(buffer);
                    buffer = larger;
                }
                else if (start > 0)
                {
                    buffer.AsSpan(start, filled - start).CopyTo(buffer);
                    filled -= start;
                    start = 0;
                }

                int read = stream.Read(buffer, filled, buffer.Length - filled);
                filled += read;
                end = read == 0;
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buffer);
        }
    }

    // The bytes of a UTF-8 byte order mark to skip (3 or 0), or -1 for a UTF-16 or UTF-32 one (as StreamReader detects them).
    private static int ByteOrderMark(FileStream stream)
    {
        Span<byte> head = stackalloc byte[4];
        ReadOnlySpan<byte> bytes = head[..stream.ReadAtLeast(head, head.Length, throwOnEndOfStream: false)];
        return bytes.StartsWith((ReadOnlySpan<byte>)[0xEF, 0xBB, 0xBF]) ? 3
            : bytes.StartsWith((ReadOnlySpan<byte>)[0xFE, 0xFF]) || bytes.StartsWith((ReadOnlySpan<byte>)[0xFF, 0xFE])
              || bytes.StartsWith((ReadOnlySpan<byte>)[0x00, 0x00, 0xFE, 0xFF]) ? -1
            : 0;
    }

    // The first line of `data`: its length without the line end, and the bytes it takes with it. Not found while more
    // can come (no line end yet, or a "\r" last whose "\n" may follow); at the end, the rest is the last line.
    private static bool NextLine(ReadOnlySpan<byte> data, bool end, out int length, out int consumed)
    {
        int at = data.IndexOfAny(LineEnds);
        if (at >= 0 && (data[at] == (byte)'\n' || at + 1 < data.Length || end))
        {
            length = at;
            consumed = at + (data[at] == (byte)'\r' && at + 1 < data.Length && data[at + 1] == (byte)'\n' ? 2 : 1);
            return true;
        }

        length = consumed = data.Length;
        return end && data.Length > 0;
    }

    // A line's value; blank (and null) for a line of white space only.
    private static JsonNode? Parse(ReadOnlySpan<byte> line, string path, int number, out bool blank)
    {
        int first = line.IndexOfAnyExcept(AsciiWhiteSpace);
        blank = first < 0;
        if (blank)
        {
            return null;
        }

        try
        {
            if (line[first] < 0x80 && System.Text.Unicode.Utf8.IsValid(line))
            {
                return JsonNode.Parse(line);
            }

            // Other white space, or bytes that are not UTF-8: the text File.ReadLines reads (invalid bytes as U+FFFD).
            string text = Encoding.UTF8.GetString(line);
            blank = string.IsNullOrWhiteSpace(text);
            return blank ? null : JsonNode.Parse(text);
        }
        catch (JsonException ex)
        {
            throw new InvalidDataException($"{path}, line {number}: {ex.Message}", ex);
        }
    }

    // A file in another encoding than UTF-8, read as text.
    private static IEnumerable<(JsonNode? Node, int Line)> FromText(string path)
    {
        int number = 0;
        foreach (string line in File.ReadLines(path))
        {
            number++;
            if (string.IsNullOrWhiteSpace(line))
            {
                continue;
            }

            JsonNode? node;
            try
            {
                node = JsonNode.Parse(line);
            }
            catch (JsonException ex)
            {
                throw new InvalidDataException($"{path}, line {number}: {ex.Message}", ex);
            }

            yield return (node, number);
        }
    }
}

// Where a data file's images come from: a folder (the data file's, or the one given) or a zip opened read-only, of
// which only the image entries the data names are read. Absolute paths are read from disk (one that is not there, a path
// from the machine the data was made on, by its longest trailing part under the root); data URLs are decoded; remote
// URLs are refused.
internal sealed class TuningImageSource : IDisposable
{
    private static readonly string[] ImageExtensions =
        [".png", ".jpg", ".jpeg", ".jpe", ".jfif", ".gif", ".bmp", ".webp", ".tif", ".tiff", ".ppm", ".pgm", ".pbm", ".pnm"];

    // Whether `extension` is one of the image files' (case ignored).
    private static bool IsImageExtension(string extension)
    {
        foreach (string known in ImageExtensions)
        {
            if (string.Equals(known, extension, StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }
        }

        return false;
    }

    private readonly string _folder;
    private readonly string? _zipPath;
    private readonly ZipArchive? _zip;
    private readonly Dictionary<string, ZipArchiveEntry>? _entries;
    private readonly string? _top;        // the zip's one top-level folder, when everything is in one
    private readonly string? _stem;       // the zip's file name without its extension
    private readonly Dictionary<string, ZipArchiveEntry?>? _endings;   // every trailing part of every entry's path; null: several entries end so

    /// <summary>Throws when <paramref name="images"/> is given and is neither a folder nor a .zip file (named as the <paramref name="what"/> root).</summary>
    public static void CheckRoot(string? images, string what = "images")
    {
        if (images is not null && !Directory.Exists(images) && !(File.Exists(images) && string.Equals(Path.GetExtension(images), ".zip", StringComparison.OrdinalIgnoreCase)))
        {
            throw new DirectoryNotFoundException($"The {what} root {images} is neither a folder nor a .zip file.");
        }
    }

    // The binary kinds its records' parts are made by (the read's, handed over).
    public IReadOnlyList<IBinaryPartKind> Kinds { get; init; } = [];

    public TuningImageSource(string dataPath, string? images, string what = "images")
    {
        CheckRoot(images, what);
        string root = images ?? Path.GetDirectoryName(Path.GetFullPath(dataPath)) ?? ".";
        if (images is not null && File.Exists(images) && string.Equals(Path.GetExtension(images), ".zip", StringComparison.OrdinalIgnoreCase))
        {
            _zipPath = images;
            _folder = Path.GetDirectoryName(Path.GetFullPath(images)) ?? ".";
            _zip = new ZipArchive(new FileStream(images, FileMode.Open, FileAccess.Read, FileShare.Read), ZipArchiveMode.Read, leaveOpen: false);
            _entries = new Dictionary<string, ZipArchiveEntry>(StringComparer.Ordinal);
            foreach (var entry in _zip.Entries.Where(e => e.FullName.Length > 0 && !e.FullName.EndsWith('/')))
            {
                _entries.TryAdd(Normalize(entry.FullName), entry);
            }

            // Each entry under its trailing parts too (a/b/c.png as b/c.png and c.png), made once for every lookup.
            _endings = new Dictionary<string, ZipArchiveEntry?>(StringComparer.Ordinal);
            foreach (var (key, entry) in _entries)
            {
                for (int at = key.IndexOf('/', StringComparison.Ordinal); at >= 0; at = key.IndexOf('/', at + 1))
                {
                    string ending = key[(at + 1)..];
                    _endings[ending] = _endings.ContainsKey(ending) ? null : entry;
                }
            }

            var tops = _entries.Keys.Select(k => k.IndexOf('/', StringComparison.Ordinal) is var at and > 0 ? k[..at] : null).Distinct().ToList();
            _top = tops is [{ } only] ? only : null;
            _stem = Path.GetFileNameWithoutExtension(images);
        }
        else
        {
            _folder = root;
        }
    }

    /// <summary>The image <paramref name="reference"/> names, for the record at <paramref name="where"/>.</summary>
    public ChatImage Load(string reference, string where)
    {
        if (string.IsNullOrWhiteSpace(reference))
        {
            throw new InvalidDataException($"{where}: an image entry is empty.");
        }

        string text = reference.Trim();
        if (text.StartsWith("data:", StringComparison.OrdinalIgnoreCase))
        {
            try
            {
                return ChatImage.FromDataUrl(text);
            }
            catch (FormatException ex)
            {
                throw new InvalidDataException($"{where}: {ex.Message}", ex);
            }
        }

        if (Uri.TryCreate(text, UriKind.Absolute, out var uri) && uri.Scheme is "http" or "https" or "ftp" or "s3" or "gs")
        {
            throw new InvalidDataException($"{where}: the image {text} is remote; Idrak reads local images only (download them, then give their folder or zip as the images root).");
        }

        if (Path.IsPathFullyQualified(text) && (File.Exists(text) || _zip is null && !Trailing(Normalize(text)).Any(p => File.Exists(Path.Combine(_folder, p)))))
        {
            return FromFile(text, where);
        }

        // A path from the machine the data was made on (/workspace/pdf_images/0012/page_013.jpg) is found by its longest
        // trailing part under the images root (pdf_images/0012/page_013.jpg, else 0012/page_013.jpg, ...).
        return _zip is null ? FromFolder(text, where) : FromZip(text, where);
    }

    public void Dispose() => _zip?.Dispose();

    /// <summary>
    /// The part <paramref name="reference"/> names (a path under the root or in the zip, or a data URL), as a part of the
    /// binary kind <paramref name="kind"/> (Idrak.Audio's "audio"), for the record
    /// at <paramref name="where"/>.
    /// </summary>
    /// <exception cref="InvalidDataException">No binary kind of that name is found, or the reference is empty, remote or not a part of it.</exception>
    public ChatPart LoadPart(string kind, string reference, string where)
    {
        if (TuningRecordImages.Binary(Kinds, kind) is not { } binary)
        {
            throw new InvalidDataException($"{where}: the record names a '{kind}' part ({reference}) and no '{kind}' part kind made from bytes is handed over "
                + "(TuningDataOptions.PartKinds: Idrak.Audio's for 'audio').");
        }

        if (string.IsNullOrWhiteSpace(reference))
        {
            throw new InvalidDataException($"{where}: an {kind} entry is empty.");
        }

        string text = reference.Trim();
        if (text.StartsWith("data:", StringComparison.OrdinalIgnoreCase))
        {
            int comma = text.IndexOf(',', StringComparison.Ordinal);
            string[] header = comma < 0 ? [] : text[5..comma].Split(';', StringSplitOptions.TrimEntries);
            if (comma < 0 || !header.Skip(1).Contains("base64", StringComparer.OrdinalIgnoreCase))
            {
                throw new InvalidDataException($"{where}: an {kind} data URL must be base64 (data:{kind}/...;base64,...).");
            }

            try
            {
                return binary.FromBytes(Convert.FromBase64String(text[(comma + 1)..]), header[0].Length == 0 ? null : header[0]);
            }
            catch (Exception ex) when (ex is FormatException or ArgumentException)
            {
                throw new InvalidDataException($"{where}: {ex.Message}", ex);
            }
        }

        if (Uri.TryCreate(text, UriKind.Absolute, out var uri) && uri.Scheme is "http" or "https" or "ftp" or "s3" or "gs")
        {
            throw new InvalidDataException($"{where}: the {kind} {text} is remote; Idrak reads local files only (download them, then give their folder or zip as the {binary.RecordKeys.List} root).");
        }

        if (_zip is not null && !(Path.IsPathFullyQualified(text) && File.Exists(text)))
        {
            string name = Normalize(text);
            var entry = Find(name) ?? throw new FileNotFoundException($"{where}: the {kind} {reference} is not in {_zipPath} (looked for '{name}' and for an entry ending in each trailing part of it).", reference);
            if (entry.Length == 0 || entry.Length > Array.MaxLength)
            {
                throw new InvalidDataException($"{where}: the {kind} {entry.FullName} in {_zipPath} is {(entry.Length == 0 ? "empty" : $"{entry.Length:N0} bytes, too large for one part")}.");
            }

            return ReadPart(binary, entry.Open(), (int)entry.Length, where, entry.FullName);
        }

        string path = Path.IsPathFullyQualified(text) && File.Exists(text) ? text : FolderPath(text);
        if (!File.Exists(path))
        {
            throw new FileNotFoundException($"{where}: {kind} file not found: {path}", path);
        }

        long size = new FileInfo(path).Length;
        if (size == 0 || size > Array.MaxLength)
        {
            throw new InvalidDataException($"{where}: the {kind} file {path} is {(size == 0 ? "empty" : $"{size:N0} bytes, too large for one part")}.");
        }

        return ReadPart(binary, File.OpenRead(path), (int)size, where, path);
    }

    // The part's bytes read through a pooled block into the part's own array (one allocation per part, rule 10).
    private static ChatPart ReadPart(IBinaryPartKind kind, Stream stream, int length, string where, string name)
    {
        byte[] block = ArrayPool<byte>.Shared.Rent(length);
        try
        {
            using (stream)
            {
                stream.ReadExactly(block.AsSpan(0, length));
            }

            return kind.FromBytes(block.AsSpan(0, length), null);
        }
        catch (ArgumentException ex)
        {
            throw new InvalidDataException($"{where}: {name}: {ex.Message}", ex);
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(block);
        }
    }

    // A relative path under the folder, else its longest trailing part that is a file there; the direct path when none is.
    private string FolderPath(string reference)
    {
        string direct = Path.Combine(_folder, reference);
        if (File.Exists(direct))
        {
            return direct;
        }

        foreach (string part in Trailing(Normalize(reference)).Skip(1))
        {
            string path = Path.Combine(_folder, part);
            if (File.Exists(path))
            {
                return path;
            }
        }

        return direct;                                                          // names the path as given
    }

    private static ChatImage FromFile(string path, string where)
    {
        if (!File.Exists(path))
        {
            throw new FileNotFoundException($"{where}: image file not found: {path}", path);
        }

        var image = ChatImage.FromFile(path);
        return IsImageExtension(Path.GetExtension(path)) || image.MediaType is not null ? image
            : throw new InvalidDataException($"{where}: {path} is not an image (no image file extension and no PNG, JPEG, GIF, BMP, WebP or TIFF signature).");
    }

    // A relative path under the folder; else its longest trailing part that is a file there.
    private ChatImage FromFolder(string reference, string where) => FromFile(FolderPath(reference), where);

    // The path and its trailing parts, longest first: a/b/c.png, b/c.png, c.png.
    private static IEnumerable<string> Trailing(string path)
    {
        for (int at = -1; ; at = path.IndexOf('/', at + 1))
        {
            yield return path[(at + 1)..];
            if (path.IndexOf('/', at + 1) < 0)
            {
                yield break;
            }
        }
    }

    private ChatImage FromZip(string reference, string where)
    {
        string name = Normalize(reference);
        var entry = Find(name) ?? throw new FileNotFoundException(
            $"{where}: the image {reference} is not in {_zipPath} (looked for '{name}'{(_top is null ? "" : $" and '{_top}/{name}'")}, and for an entry ending in "
            + $"each trailing part of it: {string.Join(", ", Trailing(name).Select(p => $"'/{p}'" + (_endings!.TryGetValue(p, out var e) && e is null ? " (in several entries)" : "")))}).", reference);
        if (!IsImageExtension(Path.GetExtension(entry.FullName)))
        {
            throw new InvalidDataException($"{where}: the entry {entry.FullName} of {_zipPath} is not an image file ({string.Join(", ", ImageExtensions.Order(StringComparer.Ordinal))}); only images are read from the zip.");
        }

        if (entry.Length > Array.MaxLength)
        {
            throw new InvalidDataException($"{where}: the entry {entry.FullName} of {_zipPath} is {entry.Length:N0} bytes, too large for one image.");
        }

        if (entry.Length == 0)
        {
            throw new InvalidDataException($"{where}: the image {entry.FullName} in {_zipPath} is empty.");
        }

        // Inflated straight into the image's own array (a page is a large-object allocation: one, not a buffer and a copy).
        using var stream = entry.Open();
        return ChatImage.FromStream(stream, (int)entry.Length);
    }

    // The entry a relative path names: exactly; under the zip's one top folder; without a first folder named as the zip
    // (images/a.png in images.zip holding a.png); or the one entry ending in the path's longest trailing part that some
    // entry ends in (/workspace/pdf_images/1/p.jpg finds downloaded_images/pdf_images/1/p.jpg; a part several entries end
    // in finds none).
    private ZipArchiveEntry? Find(string name)
    {
        if (_entries!.TryGetValue(name, out var entry)
            || (_top is not null && _entries.TryGetValue($"{_top}/{name}", out entry))
            || (_stem is not null && name.StartsWith(_stem + "/", StringComparison.Ordinal) && _entries.TryGetValue(name[(_stem.Length + 1)..], out entry)))
        {
            return entry;
        }

        foreach (string part in Trailing(name))
        {
            if (_entries.TryGetValue(part, out entry))
            {
                return entry;
            }

            if (_endings!.TryGetValue(part, out var ending))
            {
                return ending;                                                  // null when several entries end so
            }
        }

        return null;
    }

    private static string Normalize(string path)
    {
        string name = path.Replace('\\', '/');
        if (name.Length >= 2 && name[1] == ':' && char.IsAsciiLetter(name[0]))
        {
            name = name[2..];                                                   // a drive (C:/data/a.png) is the other machine's
        }

        while (name.StartsWith("./", StringComparison.Ordinal))
        {
            name = name[2..];
        }

        return name.TrimStart('/');
    }
}

// An image part not read yet: the index of the record's "images" entry it stands for, or the reference a part gave
// itself (a path or data URL in the part: Index unused). The formats read a record's text first, check the count of its
// images, then read them when the record is taken.
internal sealed record PendingImage(int Index, string? Reference = null) : ChatPart
{
    public override string Kind => ChatParts.Image;
}

// A part of a binary kind (IBinaryPartKind: Idrak.Audio's "audio") not read yet, as PendingImage: the index of the
// entry of the record's list of that kind (its RecordKeys.List, "audios"), or the part's own reference.
internal sealed record PendingPart(string PartKind, int Index, string? Reference = null) : ChatPart
{
    public override string Kind => PartKind;
}

// A record read and checked, its images and binary parts not read yet: the transcript with a PendingImage (PendingPart)
// for each image (binary) part (but those that carry their bytes), the "images" entries (and each kind's list entries,
// by kind) they take, how many image and binary parts it has and where the record is.
internal sealed record PendingRecord(ChatTranscript Transcript, IReadOnlyList<string> References, int Images, string Where)
{
    public IReadOnlyDictionary<string, List<string>> PartReferences { get; init; } = NoParts;

    public int Parts { get; init; }

    public static readonly IReadOnlyDictionary<string, List<string>> NoParts = OrderedNames<List<string>>.Empty;
}

// The placeholders counted while a record's messages are read: image parts and <image> markers, and each binary kind's
// parts and markers (<audio>), each numbered from 0 in its own list.
internal struct PendingCounts
{
    public int Images;
    private List<(string Kind, int Count)>? _parts;                           // by kind, a handful (shared by copies, as the counts were)

    // The next number of the kind's placeholders (counted up).
    public int Next(string kind)
    {
        _parts ??= [];
        for (int i = 0; i < _parts.Count; i++)
        {
            if (_parts[i].Kind == kind)
            {
                int count = _parts[i].Count;
                _parts[i] = (kind, count + 1);
                return count;
            }
        }

        _parts.Add((kind, 1));
        return 0;
    }

    // The kind's placeholders counted.
    public readonly int Of(string kind)
    {
        foreach (var (counted, count) in _parts ?? [])
        {
            if (counted == kind)
            {
                return count;
            }
        }

        return 0;
    }
}

// "transcripts": {"audio", "text"} per line or as a JSON array, the keys as Idrak.Audio's "transcripts" speech source reads
// them (audio, audio_filepath, path or file; text, transcript or sentence), so NeMo manifests read too: each row a
// conversation of the user's sound and the prompt (TuningDataOptions.Prompt), answered by the text.
internal sealed class TranscriptsDataFormat : ITuningDataFormat
{
    private static readonly string[] AudioKeys = ["audio", "audio_filepath", "path", "file"], TextKeys = ["text", "transcript", "sentence"];

    public string Name => TuningDataFormats.Transcripts;

    public bool Recognizes(JsonObject record) =>
        record["messages"] is null && record["conversations"] is null && AudioKeys.Any(k => record[k] is JsonValue) && TextKeys.Any(k => record[k] is JsonValue);

    public IEnumerable<ChatTranscript> Read(string path, TuningDataOptions? options = null) => TuningRecordImages.Read(path, options, (r, w, _) => Pending(r, w, options));

    public PendingConversations ReadPending(string path, TuningDataOptions? options = null) => TuningRecordImages.ReadPending(path, options, (r, w, _) => Pending(r, w, options));

    // The row's sound is a part of the "audio" kind (a speech transcript is audio's by definition), read through the
    // binary kind of that name when the record is taken.
    private static PendingRecord Pending(JsonObject record, string where, TuningDataOptions? options)
    {
        string? sound = AudioKeys.Select(k => (string?)record[k]).FirstOrDefault(v => !string.IsNullOrWhiteSpace(v));
        string? text = TextKeys.Select(k => (string?)record[k]).FirstOrDefault(v => v is not null);
        if (sound is null || text is null)
        {
            throw new InvalidDataException($"{where}: a transcript row needs a sound ({string.Join(", ", AudioKeys)}) and its text ({string.Join(", ", TextKeys)}).");
        }

        string prompt = options?.Prompt ?? "Transcribe.";
        ChatPart[] user = prompt.Length == 0 ? [new PendingPart(ChatParts.Audio, -1, sound)] : [new PendingPart(ChatParts.Audio, -1, sound), new ChatText(prompt)];
        var transcript = new ChatTranscript([new ChatMessage("user", user), new ChatMessage("assistant", text)], []);
        return TuningRecordImages.Check(transcript, new PendingCounts(), [], $"{TuningRecordImages.Marker} markers", where, []);
    }
}

// What the two library formats share: placeholders found while a record's messages are read, checked against its
// "images" list, then filled in place. Each format reads a record into a transcript whose images are placeholders
// (`pending`); Read fills each record's images as the record is read (streamed), ReadPending keeps every record and reads
// a record's images only when it is taken.
internal static class TuningRecordImages
{
    // Each format reads a record at `where` with the binary kinds known when the read began (their keys: lists and
    // markers), taken once per read.
    public static IEnumerable<ChatTranscript> Read(string path, TuningDataOptions? options, Func<JsonObject, string, IReadOnlyList<IBinaryPartKind>, PendingRecord> pending)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        var records = TuningRecords.Read(path);
        TuningImageSource.CheckRoot(options?.Images);
        return Iterate();

        IEnumerable<ChatTranscript> Iterate()
        {
            IReadOnlyList<IBinaryPartKind> kinds = TuningRecordImages.BinaryKinds(options);
            using var source = new TuningImageSource(path, options?.Images) { Kinds = kinds };
            using var audios = AudioSource(path, options, source, kinds);
            foreach (var (record, where) in records)
            {
                yield return Fill(pending(record, where, kinds), source, audios);
            }
        }
    }

    // Where binary parts (sounds) come from: their own root when given, else where the images come from.
    private static TuningImageSource AudioSource(string path, TuningDataOptions? options, TuningImageSource images, IReadOnlyList<IBinaryPartKind> kinds) =>
        options?.Audios is { } root ? new TuningImageSource(path, root, "audios") { Kinds = kinds } : images;

    public static PendingConversations ReadPending(string path, TuningDataOptions? options, Func<JsonObject, string, IReadOnlyList<IBinaryPartKind>, PendingRecord> pending)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        var records = TuningRecords.Read(path);
        TuningImageSource.CheckRoot(options?.Images);
        IReadOnlyList<IBinaryPartKind> kinds = TuningRecordImages.BinaryKinds(options);
        var read = new List<PendingRecord>();
        int images = 0;
        foreach (var (record, where) in records)
        {
            var one = pending(record, where, kinds);
            read.Add(one);
            images += one.Images;
        }

        var source = new TuningImageSource(path, options?.Images) { Kinds = kinds };   // opened once every record has read
        var audios = AudioSource(path, options, source, kinds);
        return new PendingConversations(read.Count, images, i => Fill(read[i], source, audios), ReferenceEquals(audios, source) ? source : new Both(source, audios));
    }

    private sealed class Both(IDisposable a, IDisposable b) : IDisposable
    {
        public void Dispose()
        {
            a.Dispose();
            b.Dispose();
        }
    }

    public const string Marker = "<image>";

    // Whether a failure while reading the record at `where` is rethrown as an InvalidDataException naming it (one that
    // already names it, or a missing file, is not).
    public static bool Rewrap(Exception ex, string where) =>
        ex is FormatException or NotSupportedException or InvalidOperationException or ArgumentException or JsonException
        || (ex is InvalidDataException && !ex.Message.StartsWith(where, StringComparison.Ordinal));

    // The parts of a text with each <image> marker a pending image and each marker of one of `kinds` (its
    // RecordKeys.Marker, <audio>) a pending part of that kind, numbered from `next`'s counts (counted up).
    public static IEnumerable<ChatPart> Split(string text, ref PendingCounts next, bool images, IReadOnlyList<IBinaryPartKind> kinds)
    {
        var parts = new List<ChatPart>();
        int from = 0;
        while (true)
        {
            int at = images ? text.IndexOf(Marker, from, StringComparison.Ordinal) : -1, length = Marker.Length;
            IBinaryPartKind? found = null;
            foreach (var kind in kinds)
            {
                string marker = kind.RecordKeys.Marker;
                int position = text.IndexOf(marker, from, StringComparison.Ordinal);
                if (position >= 0 && (at < 0 || position < at))
                {
                    (at, length, found) = (position, marker.Length, kind);
                }
            }

            if (at < 0)
            {
                break;
            }

            if (at > from)
            {
                parts.Add(new ChatText(text[from..at]));
            }

            parts.Add(found is null ? new PendingImage(next.Images++) : new PendingPart(found.Name, next.Next(found.Name)));
            from = at + length;
        }

        if (from < text.Length)
        {
            parts.Add(new ChatText(from == 0 ? text : text[from..]));
        }

        return parts;
    }

    // The record's "images" entries as references (strings, or objects with a "path"); null when it has none.
    public static List<string>? References(JsonObject record, string where) => References(record, "images", "image", where);

    // The record's `key` entries ("images", a binary kind's list: "audios") as references (strings, or objects with a
    // "path"), each one a `what` ("image", "audio"); null when it has none.
    public static List<string>? References(JsonObject record, string key, string what, string where)
    {
        if (record[key] is not { } node)
        {
            return null;
        }

        if (node is JsonValue single && single.GetValueKind() == JsonValueKind.String)
        {
            return [single.GetValue<string>()];
        }

        if (node is not JsonArray list)
        {
            throw new InvalidDataException($"{where}: \"{key}\" is a list of {what} paths, not {node.ToJsonString()}.");
        }

        var references = new List<string>(list.Count);
        foreach (var item in list)
        {
            references.Add(item switch
            {
                JsonValue v when v.GetValueKind() == JsonValueKind.String => v.GetValue<string>(),
                JsonObject o when o["path"] is JsonValue p && p.GetValueKind() == JsonValueKind.String => p.GetValue<string>(),
                _ => throw new InvalidDataException($"{where}: an entry of \"{key}\" is a path (or an object with a \"path\"), not {item?.ToJsonString() ?? "null"}."),
            });
        }

        return references;
    }

    // The record, after checking there is one entry of `references` per image placeholder (`placeholders.Images` of them:
    // bare parts and markers; parts that name their own image are pending too, and counted apart) and, for each of the
    // binary `kinds`, one entry of the record's list of that kind (its RecordKeys.List, "audios") per placeholder of it.
    public static PendingRecord Check(ChatTranscript transcript, PendingCounts placeholders, IReadOnlyList<string> references, string what, string where,
        IReadOnlyList<IBinaryPartKind> kinds, JsonObject? record = null)
    {
        if (placeholders.Images != references.Count)
        {
            throw new InvalidDataException($"{where}: {placeholders.Images} {what} for {references.Count} entr{(references.Count == 1 ? "y" : "ies")} of \"images\"; "
                + "each image needs its own placeholder, in the order of the list.");
        }

        List<KeyValuePair<string, List<string>>>? lists = null;              // by kind, in the kinds' order
        foreach (var kind in kinds)
        {
            var keys = kind.RecordKeys;
            var listed = record is null ? null : References(record, keys.List, kind.Name, where);
            int count = placeholders.Of(kind.Name);
            if (count != (listed?.Count ?? 0))
            {
                throw new InvalidDataException($"{where}: {count} {kind.Name} placeholder{(count == 1 ? "" : "s")} (bare {kind.Name} parts and {keys.Marker} markers) for "
                    + $"{listed?.Count ?? 0} entr{(listed?.Count == 1 ? "y" : "ies")} of \"{keys.List}\"; each {kind.Name} part needs its own placeholder, in the order of the list.");
            }

            if (listed is not null)
            {
                (lists ??= []).Add(new(kind.Name, listed));
            }
        }

        int images = 0, parts = 0;
        foreach (var message in transcript.Messages)
        {
            images += message.Parts.Count(p => p is PendingImage or ChatImage);     // the parts that carry their bytes are read already
            parts += message.Parts.Count(p => p is PendingPart || (p is not ChatText and not ChatImage && IsBinary(kinds, p.Kind)));
        }

        return new PendingRecord(transcript, references, images, where) { PartReferences = lists is null ? PendingRecord.NoParts : new OrderedNames<List<string>>(lists), Parts = parts };
    }

    // The binary kinds a read's records may hold: those the caller hands over (TuningDataOptions.PartKinds).
    internal static IReadOnlyList<IBinaryPartKind> BinaryKinds(TuningDataOptions? options) => ChatParts.Binary(options?.PartKinds);

    // A part by the kind its "type" names: the read's binary kinds, then the library's.
    internal static ChatPart PartFromJson(JsonNode? part, IReadOnlyList<IBinaryPartKind> kinds) => ChatParts.FromJson(part, kinds);

    internal static IReadOnlyList<ChatPart> ContentFromJson(JsonNode? content, IReadOnlyList<IBinaryPartKind> kinds) => ChatParts.ContentFromJson(content, kinds);

    // Whether `kind` is the name of one of the binary kinds.
    public static IBinaryPartKind? Binary(IReadOnlyList<IBinaryPartKind> kinds, string? kind)
    {
        foreach (var binary in kinds)
        {
            if (binary.Name == kind)
            {
                return binary;
            }
        }

        return null;
    }

    private static bool IsBinary(IReadOnlyList<IBinaryPartKind> kinds, string kind) => Binary(kinds, kind) is not null;

    // The record's transcript with each pending image and binary part read (an "images" entry, or an entry of a kind's
    // list, once, however many placeholders take it).
    public static ChatTranscript Fill(PendingRecord record, TuningImageSource source, TuningImageSource? audios = null)
    {
        if (record.Images == 0 && record.Parts == 0)
        {
            return record.Transcript;
        }

        string where = record.Where;
        var parts = audios ?? source;
        try
        {
            var images = new ChatImage?[record.References.Count];
            List<(string Kind, ChatPart?[] Done)>? read = null;                 // the parts read, by kind (a handful)
            ChatPart Listed(PendingPart pending)
            {
                read ??= [];
                var references = record.PartReferences[pending.PartKind];
                int at = read.FindIndex(r => r.Kind == pending.PartKind);
                if (at < 0)
                {
                    read.Add((pending.PartKind, new ChatPart?[references.Count]));
                    at = read.Count - 1;
                }

                var done = read[at].Done;

                return done[pending.Index] ??= parts.LoadPart(pending.PartKind, references[pending.Index], where);
            }

            var messages = record.Transcript.Messages.Select(m => m.Parts.Any(p => p is PendingImage or PendingPart)
                ? m with
                {
                    Parts = [.. m.Parts.Select(p => p switch
                    {
                        PendingImage pending => pending.Reference is { } own ? source.Load(own, where) : images[pending.Index] ??= source.Load(record.References[pending.Index], where),
                        PendingPart pending => pending.Reference is { } own ? parts.LoadPart(pending.PartKind, own, where) : Listed(pending),
                        _ => p,
                    })],
                }
                : m).ToList();
            return record.Transcript with { Messages = messages };
        }
        catch (Exception ex) when (Rewrap(ex, where))
        {
            throw new InvalidDataException($"{where}: {ex.Message}", ex);
        }
    }
}

// "messages": JSON Lines (or an array) of {"messages": [...], "tools": [...]}, image parts from the chat JSON, a path, a
// data URL, or the record's "images" list (bare image parts and, with that list, <image> markers in text).
internal sealed class MessagesDataFormat : ITuningDataFormat
{
    public string Name => TuningDataFormats.Messages;

    public bool Recognizes(JsonObject record) => record["messages"] is JsonArray;

    public IEnumerable<ChatTranscript> Read(string path, TuningDataOptions? options = null) => TuningRecordImages.Read(path, options, Pending);

    public PendingConversations ReadPending(string path, TuningDataOptions? options = null) => TuningRecordImages.ReadPending(path, options, Pending);

    // The record at `where` with its images as placeholders, their count checked against its "images" (and each binary
    // kind's parts against its list).
    private static PendingRecord Pending(JsonObject record, string where, IReadOnlyList<IBinaryPartKind> kinds)
    {
        try
        {
            var references = TuningRecordImages.References(record, where);
            IReadOnlyList<IBinaryPartKind> listed = [.. kinds.Where(k => record[k.RecordKeys.List] is not null)];   // their markers take the list
            var pending = new PendingCounts();
            var transcript = ChatTranscript.Parse(record, content => Content(content, references is not null, kinds, listed, ref pending));
            if (references is null && pending.Images > 0)
            {
                throw new InvalidDataException($"{where}: {pending.Images} image part{(pending.Images == 1 ? "" : "s")} without data or a path, and no \"images\" list to take them from.");
            }

            return TuningRecordImages.Check(transcript, pending, references ?? [], "image placeholders (bare image parts and <image> markers)", where, kinds, record);
        }
        catch (Exception ex) when (TuningRecordImages.Rewrap(ex, where))
        {
            throw new InvalidDataException($"{where}: {ex.Message}", ex);
        }
    }

    // Markers: <image> markers take the record's "images" when it has that list, a binary kind's markers (<audio>) its
    // list ("audios", the kinds in `listed`); a text without the list for a marker keeps it as text.
    private static IReadOnlyList<ChatPart> Content(JsonNode? content, bool markers, IReadOnlyList<IBinaryPartKind> kinds, IReadOnlyList<IBinaryPartKind> listed,
        ref PendingCounts pending)
    {
        switch (content)
        {
            case null:
                return [];
            case JsonValue v when v.GetValueKind() == JsonValueKind.String:
                string text = v.GetValue<string>();
                return text.Length == 0 ? [] : [.. Split(text, markers, listed, ref pending)];
            case JsonArray items:
                var parts = new List<ChatPart>(items.Count);
                foreach (var item in items)
                {
                    if (item is JsonObject o && (string?)o["type"] is (ChatParts.Image or "image_url") and var type)
                    {
                        var (reference, bare) = Image(o, type);
                        if (bare)
                        {
                            parts.Add(new PendingImage(pending.Images++));
                        }
                        else if (reference is not null)
                        {
                            parts.Add(new PendingImage(-1, reference));               // read when the record is taken
                        }
                        else
                        {
                            parts.Add(TuningRecordImages.PartFromJson(o, kinds));
                        }
                    }
                    else if (item is JsonObject a && TuningRecordImages.Binary(kinds, (string?)a["type"]) is { } binary)
                    {
                        if (a["data"] is not null)
                        {
                            parts.Add(TuningRecordImages.PartFromJson(a, kinds));                  // the kind reads its bytes
                        }
                        else if (Reference(a, "path", binary.Name, "url") is { } reference)
                        {
                            parts.Add(new PendingPart(binary.Name, -1, reference));
                        }
                        else
                        {
                            parts.Add(new PendingPart(binary.Name, pending.Next(binary.Name)));
                        }
                    }
                    else if ((markers || listed.Count > 0) && item is JsonObject t && (string?)t["type"] == ChatParts.Text && (string?)t["text"] is { } inner)
                    {
                        parts.AddRange(Split(inner, markers, listed, ref pending));
                    }
                    else
                    {
                        parts.Add(TuningRecordImages.PartFromJson(item, kinds));
                    }
                }

                return parts;
            default:
                return TuningRecordImages.ContentFromJson(content, kinds);
        }
    }

    // The text's parts: its markers of the kinds whose lists the record has become pending parts; the others stay text.
    private static IEnumerable<ChatPart> Split(string text, bool markers, IReadOnlyList<IBinaryPartKind> listed, ref PendingCounts pending) =>
        markers || listed.Count > 0 ? TuningRecordImages.Split(text, ref pending, markers, listed) : [new ChatText(text)];

    private static string? Reference(JsonObject part, params ReadOnlySpan<string> keys)
    {
        foreach (string key in keys)
        {
            if (part[key] is JsonValue value && value.GetValueKind() == JsonValueKind.String)
            {
                return value.GetValue<string>();
            }
        }

        return null;
    }

    // An image part's reference: a path or URL (null when it carries its bytes as base64 "data"), or bare (no source at
    // all: the next entry of "images").
    private static (string? Reference, bool Bare) Image(JsonObject part, string type)
    {
        if (type == "image_url")
        {
            return part["image_url"] switch
            {
                JsonObject url when (string?)url["url"] is { } u => (u, false),
                JsonValue url when url.GetValueKind() == JsonValueKind.String => (url.GetValue<string>(), false),
                _ => throw new FormatException($"An image_url part needs a \"url\": {part.ToJsonString()}"),
            };
        }

        if (part["data"] is not null)
        {
            return (null, false);
        }

        foreach (string key in (ReadOnlySpan<string>)["path", "image", "url"])
        {
            if (part[key] is JsonValue value && value.GetValueKind() == JsonValueKind.String)
            {
                return (value.GetValue<string>(), false);
            }
        }

        return (null, true);
    }
}

// "sharegpt": {"conversations": [{"from", "value"}], "system", "tools", "images"} per line or as a JSON array, as
// LlamaFactory reads it: each <image> in a turn's text is the next entry of "images", and the counts must agree.
internal sealed class ShareGptDataFormat : ITuningDataFormat
{
    public string Name => TuningDataFormats.ShareGpt;

    public bool Recognizes(JsonObject record) => record["conversations"] is JsonArray;

    public IEnumerable<ChatTranscript> Read(string path, TuningDataOptions? options = null) => TuningRecordImages.Read(path, options, Pending);

    public PendingConversations ReadPending(string path, TuningDataOptions? options = null) => TuningRecordImages.ReadPending(path, options, Pending);

    // The record at `where` with its images as placeholders, their count checked against its "images" (and each binary
    // kind's markers against its list).
    private static PendingRecord Pending(JsonObject record, string where, IReadOnlyList<IBinaryPartKind> kinds)
    {
        try
        {
            if (record["conversations"] is not JsonArray)
            {
                throw new InvalidDataException($"{where}: a ShareGPT record needs \"conversations\".");
            }

            // LlamaFactory writes tools as a JSON string; the transcript reads a list.
            if (record["tools"] is JsonValue tools && tools.GetValueKind() == JsonValueKind.String)
            {
                record = (JsonObject)record.DeepClone();
                string text = tools.GetValue<string>();
                record["tools"] = string.IsNullOrWhiteSpace(text) ? null : JsonNode.Parse(text);
            }

            var pending = new PendingCounts();
            var transcript = ChatTranscript.Parse(record, value => value switch
            {
                null => [],
                JsonValue v when v.GetValueKind() == JsonValueKind.String => [.. TuningRecordImages.Split(v.GetValue<string>(), ref pending, true, kinds)],
                _ => throw new InvalidDataException($"a turn's \"value\" is text, not {value.ToJsonString()}"),
            });
            if ((string?)record["system"] is { Length: > 0 } system && transcript.Messages is not [{ Role: "system" }, ..])
            {
                transcript = transcript with { Messages = [new ChatMessage("system", system), .. transcript.Messages] };
            }

            return TuningRecordImages.Check(transcript, pending, TuningRecordImages.References(record, where) ?? [], $"{TuningRecordImages.Marker} markers", where, kinds, record);
        }
        catch (Exception ex) when (TuningRecordImages.Rewrap(ex, where))
        {
            throw new InvalidDataException($"{where}: {ex.Message}", ex);
        }
    }
}
