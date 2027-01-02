// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;
using Idrak.Abstraction.Formats;
using Idrak.Data;
using Idrak.Data.Abstractions;

namespace Idrak.Cli.Shared;

/// <summary>
/// Rows of data files for the data and train commands: read through the dataset library (CSV, TSV, JSON Lines, JSON,
/// Parquet, also compressed), written as JSON Lines, JSON or CSV by the output's extension, and shown as short cells.
/// </summary>
internal static class RowFiles
{
    /// <summary>The rows of a file (its format by extension).</summary>
    public static DatasetRows Read(string path)
    {
        if (Directory.Exists(path))
        {
            return DatasetRows.FromFolder(path, options: CodeFolders.Read);
        }

        if (!File.Exists(path))
        {
            throw new FileNotFoundException($"{path} not found.", path);
        }

        return DatasetRows.FromFile(path, CodeFolders.Read);
    }

    /// <summary>Refuses a column given with <paramref name="option"/> that no row of the file has, before any work on them; reads only as far as the row that has the last one.</summary>
    public static void CheckColumns(string path, string option, params IReadOnlyCollection<string> columns)
    {
        var missing = new HashSet<string>(columns, StringComparer.Ordinal);
        string? names = null;
        foreach (var row in Read(path))
        {
            names ??= string.Join(", ", row.Select(p => p.Key));
            missing.RemoveWhere(row.ContainsKey);
            if (missing.Count == 0)
            {
                return;
            }
        }

        if (names is not null && missing.Count > 0)
        {
            throw new UsageException(Messages.T("{0}: no row of {1} has the column '{2}' (columns: {3}).", option, path, missing.First(), names));
        }
    }

    /// <summary>The format's name for messages: csv, tsv, jsonl, json, parquet or the extension.</summary>
    public static string FormatName(string path) => DataFiles.FormatOf(path) switch
    {
        DataFormat.JsonLines => "jsonl",
        DataFormat.Json => "json",
        DataFormat.Csv => "csv",
        DataFormat.Tsv => "tsv",
        DataFormat.Parquet => "parquet",
        DataFormat.Text => "text",
        _ => Path.GetExtension(path).TrimStart('.').ToLowerInvariant(),
    };

    // The formats rows are written in, and the endings that choose them.
    private static readonly string[] Written = ["jsonl", "json", "csv", "tsv"];

    /// <summary>A file of rows named with <paramref name="option"/>, to be checked before the work that makes them (<see cref="Command.Outputs"/>): its ending must choose one of the formats <see cref="Write"/> writes.</summary>
    public static CommandOutput Output(string option, string path) =>
        new(option, path, OutputKind.File, [.. Written.Select(f => "." + f)]) { Takes = static p => Written.Contains(FormatName(p)), Packed = [".gz"] };

    /// <summary>Writes rows by the extension of <paramref name="path"/> (.jsonl, .json, .csv, .tsv); returns how many.</summary>
    public static long Write(IEnumerable<JsonObject> rows, string path)
    {
        string format = Checked(path);
        if (format != "jsonl")
        {
            rows = rows.ToList();                                              // all of them are there before the file is touched, and a table's columns are all known
        }

        using var writer = new RowWriter(path, format is "csv" or "tsv" ? Columns(rows.Select(r => r.Select(p => p.Key))) : []);
        foreach (var row in rows)
        {
            writer.Write(row);
        }

        return writer.Finish();
    }

    /// <summary>The columns of rows, given each row's: every name once, in the order they come up.</summary>
    public static IReadOnlyList<string> Columns(IEnumerable<IEnumerable<string>> rows)
    {
        var columns = new List<string>();
        var seen = new HashSet<string>(StringComparer.Ordinal);
        foreach (string key in rows.SelectMany(static r => r))
        {
            if (seen.Add(key))
            {
                columns.Add(key);
            }
        }

        return columns;
    }

    private static string Checked(string path) => FormatName(path) switch
    {
        "parquet" => throw new NotSupportedException($"{path}: writing Parquet is not in the library yet (it reads Parquet); write .jsonl, .json or .csv."),
        var format when Written.Contains(format) => format,
        _ => throw new NotSupportedException($"{path}: unknown output format; use .jsonl, .json, .csv or .tsv."),
    };

    /// <summary>
    /// A file of rows written one after another (<see cref="Write"/>'s formats, the same bytes), for work that makes them
    /// little by little: nothing is held, and after every <see cref="Flush"/> the file is whole as far as it goes (a .json's
    /// list is closed), so a run that is cut off keeps what it had. The file is made with the first row, so one that was there
    /// before stays until there is something to put in its place.
    /// </summary>
    internal sealed class RowWriter : IDisposable
    {
        private static readonly string Line = Environment.NewLine;
        private readonly string _path, _format;
        private readonly IReadOnlyList<string> _columns;
        private Stream? _file;
        private StreamWriter? _text;
        private ArrayBufferWriter<byte>? _buffer;
        private Utf8JsonWriter? _json;
        private long? _end;                                                    // where a .json's next row goes, once its list was closed: in place of the bracket

        /// <summary>A writer of <paramref name="path"/>; a .csv's and .tsv's <paramref name="columns"/> are named before the first row.</summary>
        /// <exception cref="NotSupportedException">An ending no format of rows has.</exception>
        public RowWriter(string path, IReadOnlyList<string> columns) => (_path, _format, _columns) = (path, Checked(path), columns);

        /// <summary>The rows written so far.</summary>
        public long Count { get; private set; }

        /// <summary>Writes a row.</summary>
        public void Write(JsonObject row)
        {
            Open(_columns);
            switch (_format)
            {
                case "jsonl":
                    // Each row goes to the buffer first and then to the file whole, as UTF-8 bytes; one writer serves every row.
                    _buffer ??= new ArrayBufferWriter<byte>();
                    _json ??= new Utf8JsonWriter(_buffer, new JsonWriterOptions { Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping });
                    _buffer.ResetWrittenCount();
                    _json.Reset(_buffer);
                    row.WriteTo(_json);
                    _json.Flush();
                    _file!.Write(_buffer.WrittenSpan);
                    _file.Write("\n"u8);
                    break;
                case "json":
                    if (_end is { } end)
                    {
                        _file!.Position = end;
                        _end = null;
                    }

                    _text!.Write(Count == 0 ? $"[{Line}  " : $",{Line}  ");
                    _text.Write(row.ToJsonString(CommandContext.JsonOutput).Replace(Line, Line + "  ", StringComparison.Ordinal));
                    break;
                default:
                    Cells(_columns.Select(c => Raw(row[c])));
                    break;
            }

            Count++;
        }

        /// <summary>Puts everything written in the file, which is then whole as far as it goes.</summary>
        public void Flush()
        {
            if (_file is null)
            {
                return;
            }

            _text?.Flush();
            if (_format == "json" && _end is null)
            {
                _end = _file.Position;
                _text!.Write(Count == 0 ? "[]\n" : $"{Line}]\n");
                _text.Flush();
                _file.SetLength(_file.Position);
            }

            _file.Flush();                                                     // a .gz ends a piece here, whole by itself
        }

        /// <summary>Ends the file (one without rows is made too) and gives how many rows it has.</summary>
        public long Finish()
        {
            Open(Count == 0 ? [] : _columns);                                  // a table without rows has no columns either
            Flush();
            return Count;
        }

        private void Open(IReadOnlyList<string> columns)
        {
            if (_file is not null)
            {
                return;
            }

            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(_path))!);
            _file = PackedFiles.Create(_path);
            if (_format != "jsonl")
            {
                _text = new StreamWriter(_file, new UTF8Encoding(false), leaveOpen: true);
            }

            if (_format is "csv" or "tsv")
            {
                Cells(columns);
            }
        }

        // Cell by cell into the writer: no joined line per row.
        private void Cells(IEnumerable<string> cells)
        {
            int index = 0;
            foreach (string cell in cells)
            {
                WriteCell(_text!, index++, cell, _format == "csv" ? ',' : '\t', _format == "csv" ? CsvQuoted : TsvQuoted);
            }

            _text!.WriteLine();
        }

        public void Dispose()
        {
            try
            {
                Flush();                                                       // what was written before a failure is kept
            }
            finally
            {
                _json?.Dispose();
                _text?.Dispose();
                _file?.Dispose();
                (_json, _text, _file) = (null, null, null);
            }
        }
    }

    /// <summary>A value as plain text: strings as they are, numbers invariant, lists and objects as JSON, null as empty.</summary>
    public static string Raw(JsonNode? node) => node switch
    {
        null => "",
        JsonValue v when v.TryGetValue(out string? s) => s,
        _ => node.ToJsonString(),
    };

    /// <summary>A value cut to <paramref name="width"/> characters on one line, for tables.</summary>
    public static string Cell(JsonNode? node, int width = 24)
    {
        string text = Raw(node).Replace("\r", "", StringComparison.Ordinal).Replace('\n', ' ');
        return text.Length > width ? text[..(width - 3)] + "..." : text;
    }

    /// <summary>
    /// A table cell that keeps the end of a long text (a file path: its name, where <see cref="Cell"/> would keep only
    /// the folder every row shares).
    /// </summary>
    public static string CellEnd(string text, int width = 40) =>
        text.Length > width ? "..." + text[^(width - 3)..] : text;

    /// <summary>The kind of a value: integer, number, text, bool, list, object or null.</summary>
    public static string TypeOf(JsonNode? node) => node switch
    {
        null => "null",
        JsonArray => "list",
        JsonObject => "object",
        JsonValue v => v.GetValueKind() switch
        {
            JsonValueKind.Number => v.TryGetValue(out long _) || (v.TryGetValue(out double d) && d == Math.Floor(d) && Math.Abs(d) < 1e15) ? "integer" : "number",
            JsonValueKind.True or JsonValueKind.False => "bool",
            JsonValueKind.Null => "null",
            _ => "text",
        },
        _ => "text",
    };

    /// <summary>A number from a value (a number, or text that parses as one), or null.</summary>
    public static double? Number(JsonNode? node) => node switch
    {
        JsonValue v when v.GetValueKind() == JsonValueKind.Number => DataPreparation.ParseNumber(v),
        JsonValue v when v.TryGetValue(out string? s) && double.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out double d) => d,
        JsonValue v when v.GetValueKind() is JsonValueKind.True or JsonValueKind.False => v.GetValue<bool>() ? 1 : 0,
        _ => null,
    };

    /// <summary>The column kinds over rows: a column's kind is the most general one seen (integer, number, then text).</summary>
    public static List<(string Name, string Type, long Missing)> Columns(IReadOnlyList<JsonObject> rows)
    {
        var order = new List<string>();
        var kinds = new Dictionary<string, HashSet<string>>(StringComparer.Ordinal);
        var filled = new Dictionary<string, long>(StringComparer.Ordinal);             // cells with a value, counted in the same pass
        foreach (var row in rows)
        {
            foreach (var (key, value) in row)
            {
                if (!kinds.TryGetValue(key, out var set))
                {
                    order.Add(key);
                    kinds[key] = set = [];
                }

                set.Add(TypeOf(value));
                if (value is not null)
                {
                    CollectionsMarshal.GetValueRefOrAddDefault(filled, key, out _)++;
                }
            }
        }

        return [.. order.Select(name =>
        {
            var set = kinds[name];
            set.Remove("null");
            string type = set.Count == 0 ? "null" : set.Count == 1 ? set.First()
                : set.SetEquals(["integer", "number"]) ? "number" : "mixed (" + string.Join(", ", set.Order(StringComparer.Ordinal)) + ")";
            long missing = rows.Count - filled.GetValueOrDefault(name);                // absent or null, as r[name] is null
            return (name, type, missing);
        })];
    }

    // The characters that put a cell in quotes, per delimiter.
    private static readonly SearchValues<char> CsvQuoted = SearchValues.Create(",\"\n\r");
    private static readonly SearchValues<char> TsvQuoted = SearchValues.Create("\t\"\n\r");

    // A cell after its delimiter (none before the first), quoted when it holds the delimiter, a quote or a line break.
    private static void WriteCell(TextWriter writer, int index, string text, char delimiter, SearchValues<char> quoted)
    {
        if (index > 0)
        {
            writer.Write(delimiter);
        }

        if (text.AsSpan().ContainsAny(quoted))
        {
            writer.Write('"');
            writer.Write(text.Replace("\"", "\"\"", StringComparison.Ordinal));
            writer.Write('"');
        }
        else
        {
            writer.Write(text);
        }
    }
}
