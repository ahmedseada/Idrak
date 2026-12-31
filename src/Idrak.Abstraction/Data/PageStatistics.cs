// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;

namespace Idrak.Abstraction.Data;

/// <summary>A number of a distribution and the weight of the rows that have it (<see cref="ColumnStatistics.Bins"/>).</summary>
/// <param name="Value">The number, to the distribution's step.</param>
/// <param name="Weight">The weight of its rows.</param>
public readonly record struct MeasuredBin(double Value, double Weight);

/// <summary>A word of a distribution, or a reason something is not known, and the weight it has.</summary>
/// <param name="Word">The word, or the reason.</param>
/// <param name="Weight">The weight of its rows (for a page's reason: its pages).</param>
public readonly record struct MeasuredWord(string Word, double Weight);

/// <summary>What the rows of all pages say in one column: the numbers' distribution or the words' shares, and what is not known.</summary>
public sealed class ColumnStatistics
{
    internal ColumnStatistics(MeasuredColumn column) => Column = column;

    /// <summary>The column.</summary>
    public MeasuredColumn Column { get; }

    /// <summary>The weight of the rows whose value is known.</summary>
    public double Weight { get; internal init; }

    /// <summary>The weight of the rows the column says nothing of (<see cref="MeasuredValue.None"/>).</summary>
    public double Without { get; internal init; }

    /// <summary>Why values are not known, each reason with the weight of its rows, the most first.</summary>
    public IReadOnlyList<MeasuredWord> Unknown { get; internal init; } = [];

    /// <summary>The least number (0 without any).</summary>
    public double Least { get; internal init; }

    /// <summary>The largest number (0 without any).</summary>
    public double Most { get; internal init; }

    /// <summary>The numbers' mean, by weight.</summary>
    public double Mean { get; internal init; }

    /// <summary>The numbers' standard deviation, by weight.</summary>
    public double Deviation { get; internal init; }

    /// <summary>The numbers' distribution, in order: each to the column's step, or to a multiple of it when there are many.</summary>
    public IReadOnlyList<MeasuredBin> Bins { get; internal init; } = [];

    /// <summary>The words with their weights, the most first.</summary>
    public IReadOnlyList<MeasuredWord> Words { get; internal init; } = [];

    /// <summary>The weight of the rows whose words are not listed, since there were too many different ones (0: all are).</summary>
    public double Others { get; internal init; }

    /// <summary>The weight of all rows: known, not known and without a value.</summary>
    public double Total
    {
        get
        {
            double sum = Weight + Without;
            foreach (var why in Unknown)
            {
                sum += why.Weight;
            }

            return sum;
        }
    }

    /// <summary>The number <paramref name="share"/> of the known weight lies at or under (0.5: the median); 0 without numbers.</summary>
    /// <exception cref="ArgumentOutOfRangeException">Not from 0 to 1.</exception>
    public double Quantile(double share)
    {
        if (share is not (>= 0 and <= 1))
        {
            throw new ArgumentOutOfRangeException(nameof(share), share, "A share is from 0 to 1.");
        }

        double seen = 0, wanted = share * Weight;
        foreach (var bin in Bins)
        {
            seen += bin.Weight;
            if (seen >= wanted - 1e-9 * Weight)
            {
                return bin.Value;
            }
        }

        return Bins.Count > 0 ? Bins[^1].Value : 0;
    }

    /// <summary>The share of the known weight that has <paramref name="word"/> (0 when it is not listed).</summary>
    public double Share(string word)
    {
        foreach (var entry in Words)
        {
            if (string.Equals(entry.Word, word, StringComparison.Ordinal))
            {
                return Weight > 0 ? entry.Weight / Weight : 0;
            }
        }

        return 0;
    }
}

/// <summary>What one measure said of all pages: how many it could read, and each column's distribution.</summary>
public sealed class MeasureStatistics
{
    internal MeasureStatistics(string name, string of, IReadOnlyList<ColumnStatistics> columns, ColumnStatistics rows) => (Name, Of, Columns, Rows) = (name, of, columns, rows);

    /// <summary>The measure's name.</summary>
    public string Name { get; }

    /// <summary>What its rows' weights count ("characters").</summary>
    public string Of { get; }

    /// <summary>Each column's values, in the measure's order.</summary>
    public IReadOnlyList<ColumnStatistics> Columns { get; }

    /// <summary>How many rows a page has: a distribution over the pages the measure could read, those with none among them.</summary>
    public ColumnStatistics Rows { get; }

    /// <summary>The pages it could read.</summary>
    public long Pages { get; internal init; }

    /// <summary>The weight of all its rows (all characters, all shapes).</summary>
    public double Weight { get; internal init; }

    /// <summary>Why it could not read a page, each reason with its pages, the most first.</summary>
    public IReadOnlyList<MeasuredWord> Unknown { get; internal init; } = [];

    /// <summary>The column of that name, or null.</summary>
    public ColumnStatistics? Column(string name)
    {
        foreach (var column in Columns)
        {
            if (string.Equals(column.Column.Name, name, StringComparison.Ordinal))
            {
                return column;
            }
        }

        return null;
    }
}

/// <summary>
/// One measured page kept whole: every measure's rows of it, so that what belongs together on a page stays together, and
/// how many of the pages measured it stands for.
/// </summary>
public sealed class PageSample
{
    private readonly IReadOnlyList<KeyValuePair<string, MeasuredRows>> _rows;

    /// <summary>A page that stands for <paramref name="weight"/> pages.</summary>
    /// <param name="weight">How many pages it stands for.</param>
    /// <param name="rows">Each measure's rows of it, by the measure's name.</param>
    public PageSample(double weight, IReadOnlyList<KeyValuePair<string, MeasuredRows>> rows)
    {
        ArgumentNullException.ThrowIfNull(rows);
        (Weight, _rows) = (weight > 0 && double.IsFinite(weight) ? weight : throw new ArgumentOutOfRangeException(nameof(weight), weight, "A kept page stands for more than 0 pages."), rows);
    }

    /// <summary>How many of the measured pages it stands for.</summary>
    public double Weight { get; }

    /// <summary>The measures it has rows of.</summary>
    public IReadOnlyList<KeyValuePair<string, MeasuredRows>> Rows => _rows;

    /// <summary>What the measure <paramref name="name"/> said of the page, or null when it was not among those run.</summary>
    public MeasuredRows? Of(string name)
    {
        foreach (var (measure, rows) in _rows)
        {
            if (string.Equals(measure, name, StringComparison.OrdinalIgnoreCase))
            {
                return rows;
            }
        }

        return null;
    }
}

/// <summary>
/// What a set of pages is like: for each measure (<see cref="PageMeasures"/>) the distribution of what it found, and a number
/// of the pages kept whole (<see cref="Samples"/>). Written as one JSON file and read back anywhere, also where a measure is
/// not registered; <c>idrak data measure</c> makes it, <c>idrak data synth --like</c> draws pages from it.
/// <para>The file holds numbers and words of the measures alone (a font's family among them): no text, no picture and no
/// file's name or path, unless the run was asked to name its files (<see cref="Sources"/>).</para>
/// <para>Whole pages are kept, not averages of groups: a page drawn from one has a stamp with a letter, a fax's look with grey.
/// They are taken from every kind of page (the words of the columns that tell kinds apart,
/// <see cref="MeasuredColumn.Splits"/>), at least one of each, so that a rare kind stays, each with the number of pages it
/// stands for.</para>
/// </summary>
public sealed class PageStatistics
{
    /// <summary>What the file says it is.</summary>
    public const string FileKind = "idrak page statistics";

    /// <summary>The file's version.</summary>
    public const int FileVersion = 1;

    private static readonly JsonWriterOptions Shown = new() { Indented = true, Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping, NewLine = "\n" };
    private static readonly JsonWriterOptions Compact = new() { Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    internal PageStatistics(IReadOnlyList<MeasureStatistics> measures, IReadOnlyList<PageSample> samples) => (Measures, Samples) = (measures, samples);

    /// <summary>The pages measured.</summary>
    public long Pages { get; internal init; }

    /// <summary>The pages the inputs hold: more than <see cref="Pages"/> when only a number of them was measured, or some could not be.</summary>
    public long Found { get; internal init; }

    /// <summary>The files the inputs hold.</summary>
    public long Files { get; internal init; }

    /// <summary>What was left out and why, each reason with how many files or pages ("damaged file").</summary>
    public IReadOnlyList<MeasuredWord> Skipped { get; internal init; } = [];

    /// <summary>The seed pages were chosen with (which were measured, which kept whole).</summary>
    public int Seed { get; internal init; }

    /// <summary>How many kinds of pages are told apart by the words of the columns that split them (at most the places for pages kept whole: rarer kinds share one).</summary>
    public long Groups { get; internal init; }

    /// <summary>Each measure's findings, in the order they were run.</summary>
    public IReadOnlyList<MeasureStatistics> Measures { get; }

    /// <summary>The pages kept whole, each with how many it stands for.</summary>
    public IReadOnlyList<PageSample> Samples { get; }

    /// <summary>The files measured, when the run was asked to name them; empty otherwise.</summary>
    public IReadOnlyList<string> Sources { get; internal init; } = [];

    /// <summary>The findings of the measure <paramref name="name"/>, or null.</summary>
    public MeasureStatistics? Measure(string name)
    {
        foreach (var measure in Measures)
        {
            if (string.Equals(measure.Name, name, StringComparison.OrdinalIgnoreCase))
            {
                return measure;
            }
        }

        return null;
    }

    /// <summary>One of the pages kept whole, each as likely as the pages it stands for.</summary>
    /// <exception cref="InvalidOperationException">None was kept.</exception>
    public PageSample Pick(Random random)
    {
        ArgumentNullException.ThrowIfNull(random);
        double total = 0;
        foreach (var sample in Samples)
        {
            total += sample.Weight;
        }

        double at = random.NextDouble() * total;
        foreach (var sample in Samples)
        {
            at -= sample.Weight;
            if (at < 0)
            {
                return sample;
            }
        }

        return Samples.Count > 0 ? Samples[^1] : throw new InvalidOperationException("No page was kept whole in these statistics.");
    }

    /// <summary>Writes the statistics to the file <paramref name="path"/>, whole or not at all.</summary>
    public void Write(string path)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        string partial = path + ".partial";
        try
        {
            using (var stream = new FileStream(partial, FileMode.Create, FileAccess.Write, FileShare.None))
            {
                Write(stream);
            }

            File.Move(partial, path, overwrite: true);
        }
        catch
        {
            File.Delete(partial);
            throw;
        }
    }

    /// <summary>Writes the statistics as JSON (UTF-8). The same statistics give the same bytes.</summary>
    public void Write(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);
        using var json = new Utf8JsonWriter(stream, Shown);
        var line = new ArrayBufferWriter<byte>();
        json.WriteStartObject();
        json.WriteString("kind", FileKind);
        json.WriteNumber("version", FileVersion);
        json.WriteNumber("pages", Pages);
        json.WriteNumber("found", Found);
        json.WriteNumber("files", Files);
        json.WriteNumber("seed", Seed);
        json.WriteNumber("groups", Groups);
        OnOneLine(json, line, "skipped", w => WriteWords(w, Skipped));
        json.WriteStartArray("measures");
        foreach (var measure in Measures)
        {
            json.WriteStartObject();
            json.WriteString("name", measure.Name);
            json.WriteString("of", measure.Of);
            json.WriteNumber("pages", measure.Pages);
            Number(json, "weight", measure.Weight);
            OnOneLine(json, line, "unknown", w => WriteWords(w, measure.Unknown));
            json.WritePropertyName("rows");
            WriteColumn(json, line, measure.Rows);
            json.WriteStartArray("columns");
            foreach (var column in measure.Columns)
            {
                WriteColumn(json, line, column);
            }

            json.WriteEndArray();
            json.WriteEndObject();
        }

        json.WriteEndArray();
        json.WriteStartArray("samples");
        foreach (var sample in Samples)
        {
            OnOneLine(json, line, null, w =>
            {
                w.WriteStartObject();
                Number(w, "weight", sample.Weight);
                w.WriteStartObject("rows");
                foreach (var (name, rows) in sample.Rows)
                {
                    w.WritePropertyName(name);
                    WriteRows(w, rows);
                }

                w.WriteEndObject();
                w.WriteEndObject();
            });
        }

        json.WriteEndArray();
        if (Sources.Count > 0)
        {
            json.WriteStartArray("sources");
            foreach (string source in Sources)
            {
                json.WriteStringValue(source);
            }

            json.WriteEndArray();
        }

        json.WriteEndObject();
    }

    // A value written without line breaks inside the indented file.
    private static void OnOneLine(Utf8JsonWriter json, ArrayBufferWriter<byte> buffer, string? name, Action<Utf8JsonWriter> write)
    {
        buffer.ResetWrittenCount();
        using (var one = new Utf8JsonWriter(buffer, Compact))
        {
            write(one);
        }

        if (name is not null)
        {
            json.WritePropertyName(name);
        }

        json.WriteRawValue(buffer.WrittenSpan, skipInputValidation: true);
    }

    private static void WriteWords(Utf8JsonWriter json, IReadOnlyList<MeasuredWord> words)
    {
        json.WriteStartArray();
        foreach (var (word, weight) in words)
        {
            json.WriteStartArray();
            json.WriteStringValue(word);
            json.WriteNumberValue(Short(weight));
            json.WriteEndArray();
        }

        json.WriteEndArray();
    }

    private static void WriteColumn(Utf8JsonWriter json, ArrayBufferWriter<byte> line, ColumnStatistics statistics)
    {
        var column = statistics.Column;
        json.WriteStartObject();
        json.WriteString("name", column.Name);
        json.WriteString("kind", column.Kind == MeasuredValueKind.Number ? "number" : "word");
        json.WriteString("about", column.Summary);
        Number(json, "weight", statistics.Weight);
        if (statistics.Without > 0)
        {
            Number(json, "without", statistics.Without);
        }

        if (statistics.Unknown.Count > 0)
        {
            OnOneLine(json, line, "unknown", w => WriteWords(w, statistics.Unknown));
        }

        if (column.Kind == MeasuredValueKind.Number)
        {
            json.WriteString("unit", column.Unit);
            Number(json, "step", column.Step);
            Number(json, "tolerance", column.Tolerance);
            Number(json, "least", statistics.Least);
            Number(json, "most", statistics.Most);
            Number(json, "mean", statistics.Mean);
            Number(json, "deviation", statistics.Deviation);
            OnOneLine(json, line, "bins", w =>
            {
                w.WriteStartArray();
                foreach (var (value, weight) in statistics.Bins)
                {
                    w.WriteStartArray();
                    w.WriteNumberValue(Short(value));
                    w.WriteNumberValue(Short(weight));
                    w.WriteEndArray();
                }

                w.WriteEndArray();
            });
        }
        else
        {
            json.WriteBoolean("splits", column.Splits);
            if (statistics.Others > 0)
            {
                Number(json, "others", statistics.Others);
            }

            OnOneLine(json, line, "words", w => WriteWords(w, statistics.Words));
        }

        json.WriteEndObject();
    }

    private static void WriteRows(Utf8JsonWriter json, MeasuredRows rows)
    {
        if (rows.Why is { } unknown)
        {
            WriteUnknown(json, unknown);
            return;
        }

        json.WriteStartArray();
        for (int r = 0; r < rows.Count; r++)
        {
            json.WriteStartArray();
            json.WriteNumberValue(Short(rows.Weight(r)));
            for (int c = 0; c < rows.Columns.Count; c++)
            {
                var value = rows[r, c];
                if (value.IsNumber)
                {
                    json.WriteNumberValue(Short(value.Number));
                }
                else if (value.IsWord)
                {
                    json.WriteStringValue(value.Word);
                }
                else if (value.Why is { } why)
                {
                    WriteUnknown(json, why);
                }
                else
                {
                    json.WriteNullValue();
                }
            }

            json.WriteEndArray();
        }

        json.WriteEndArray();
    }

    private static void WriteUnknown(Utf8JsonWriter json, string why)
    {
        json.WriteStartObject();
        json.WriteString("unknown", why);
        json.WriteEndObject();
    }

    private static void Number(Utf8JsonWriter json, string name, double value) => json.WriteNumber(name, Short(value));

    // A number as the file holds it: seven digits, which a file read and written again keeps.
    internal static double Short(double value)
    {
        Span<char> text = stackalloc char[32];
        return value.TryFormat(text, out int length, "G7", CultureInfo.InvariantCulture) ? double.Parse(text[..length], NumberStyles.Float, CultureInfo.InvariantCulture) : value;
    }

    /// <summary>The statistics in the file at <paramref name="path"/>.</summary>
    /// <exception cref="InvalidDataException">It is no such file, or one of a version this library does not read; the message says which.</exception>
    public static PageStatistics Read(string path)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        return Read(File.ReadAllBytes(path), path);
    }

    /// <summary>The statistics in <paramref name="json"/> (UTF-8); <paramref name="name"/> is what messages call it.</summary>
    /// <exception cref="InvalidDataException">It is no such file, or one of a version this library does not read; the message says which.</exception>
    public static PageStatistics Read(ReadOnlyMemory<byte> json, string name)
    {
        ArgumentNullException.ThrowIfNull(name);
        try
        {
            if (json.Span.StartsWith("\uFEFF"u8))
            {
                json = json[3..];
            }

            using var document = JsonDocument.Parse(json);
            var root = document.RootElement;
            if (root.ValueKind != JsonValueKind.Object || !root.TryGetProperty("kind", out var kind) || kind.ValueKind != JsonValueKind.String || kind.GetString() != FileKind)
            {
                throw new InvalidDataException($"{name}: no page statistics (idrak data measure writes them).");
            }

            int version = root.GetProperty("version").GetInt32();
            if (version is < 1 or > FileVersion)
            {
                throw new InvalidDataException($"{name}: page statistics of version {version}; this library reads up to {FileVersion}.");
            }

            var measures = root.GetProperty("measures").EnumerateArray().Select(ReadMeasure).ToList();
            var samples = new List<PageSample>();
            foreach (var one in root.GetProperty("samples").EnumerateArray())
            {
                var rows = new List<KeyValuePair<string, MeasuredRows>>();
                foreach (var property in one.GetProperty("rows").EnumerateObject())
                {
                    var measure = measures.Find(m => m.Name == property.Name) ?? throw new InvalidDataException($"{name}: a kept page has rows of {property.Name}, which is not among the measures.");
                    rows.Add(KeyValuePair.Create(property.Name, ReadRows(property.Value, [.. measure.Columns.Select(c => c.Column)])));
                }

                samples.Add(new PageSample(one.GetProperty("weight").GetDouble(), rows));
            }

            return new PageStatistics(measures, samples)
            {
                Pages = root.GetProperty("pages").GetInt64(), Found = root.GetProperty("found").GetInt64(), Files = root.GetProperty("files").GetInt64(), Seed = root.GetProperty("seed").GetInt32(),
                Groups = root.GetProperty("groups").GetInt64(), Skipped = ReadWords(root, "skipped"),
                Sources = root.TryGetProperty("sources", out var sources) ? [.. sources.EnumerateArray().Select(s => s.GetString()!)] : [],
            };
        }
        catch (Exception e) when (e is JsonException or KeyNotFoundException or InvalidOperationException or FormatException or ArgumentException)
        {
            throw new InvalidDataException($"{name}: page statistics that cannot be read ({e.Message}).", e);
        }
    }

    private static MeasureStatistics ReadMeasure(JsonElement json) =>
        new(json.GetProperty("name").GetString()!, json.GetProperty("of").GetString()!, [.. json.GetProperty("columns").EnumerateArray().Select(ReadColumn)], ReadColumn(json.GetProperty("rows")))
        {
            Pages = json.GetProperty("pages").GetInt64(), Weight = json.GetProperty("weight").GetDouble(), Unknown = ReadWords(json, "unknown"),
        };

    private static ColumnStatistics ReadColumn(JsonElement json)
    {
        string name = json.GetProperty("name").GetString()!, about = json.GetProperty("about").GetString()!;
        double Number(string key) => json.TryGetProperty(key, out var value) ? value.GetDouble() : 0;
        if (json.GetProperty("kind").GetString() == "word")
        {
            return new ColumnStatistics(MeasuredColumn.Word(name, about, json.GetProperty("splits").GetBoolean()))
            {
                Weight = Number("weight"), Without = Number("without"), Unknown = ReadWords(json, "unknown"), Words = ReadWords(json, "words"), Others = Number("others"),
            };
        }

        return new ColumnStatistics(MeasuredColumn.Number(name, json.GetProperty("unit").GetString()!, Number("step"), about) with { Tolerance = Number("tolerance") })
        {
            Weight = Number("weight"), Without = Number("without"), Unknown = ReadWords(json, "unknown"), Least = Number("least"), Most = Number("most"), Mean = Number("mean"),
            Deviation = Number("deviation"), Bins = [.. json.GetProperty("bins").EnumerateArray().Select(b => new MeasuredBin(b[0].GetDouble(), b[1].GetDouble()))],
        };
    }

    private static IReadOnlyList<MeasuredWord> ReadWords(JsonElement json, string name) =>
        json.TryGetProperty(name, out var words) ? [.. words.EnumerateArray().Select(w => new MeasuredWord(w[0].GetString()!, w[1].GetDouble()))] : [];

    private static MeasuredRows ReadRows(JsonElement json, IReadOnlyList<MeasuredColumn> columns)
    {
        var rows = new MeasuredRows(columns);
        if (json.ValueKind == JsonValueKind.Object)
        {
            rows.Unknown(json.GetProperty("unknown").GetString()!);
            return rows;
        }

        var values = new MeasuredValue[columns.Count];
        foreach (var row in json.EnumerateArray())
        {
            for (int c = 0; c < values.Length; c++)
            {
                var value = row[c + 1];
                values[c] = value.ValueKind switch
                {
                    JsonValueKind.Number => value.GetDouble(),
                    JsonValueKind.String => value.GetString()!,
                    JsonValueKind.Object => MeasuredValue.Unknown(value.GetProperty("unknown").GetString()!),
                    _ => MeasuredValue.None,
                };
            }

            rows.Add(row[0].GetDouble(), values);
        }

        return rows;
    }
}

/// <summary>How statistics are gathered (<see cref="PageStatisticsBuilder"/>): what is kept, so that they stay as small for a million pages as for a hundred.</summary>
public sealed record PageStatisticsOptions
{
    private readonly int _samples = 1000, _rows = 256, _words = 4096, _bins = 1024;

    /// <summary>The seed the pages kept whole are chosen with (0).</summary>
    public int Seed { get; init; }

    /// <summary>The most pages kept whole (1,000; 0: none). When there are more kinds of pages than this, the rarest kinds share one place.</summary>
    /// <exception cref="ArgumentOutOfRangeException">Negative.</exception>
    public int Samples
    {
        get => _samples;
        init => _samples = value >= 0 ? value : throw new ArgumentOutOfRangeException(nameof(Samples), value, "The pages kept are 0 or more.");
    }

    /// <summary>The most rows of a measure kept of a page kept whole (256), the heaviest; every row counts in the distributions.</summary>
    /// <exception cref="ArgumentOutOfRangeException">Not positive.</exception>
    public int SampleRows
    {
        get => _rows;
        init => _rows = value > 0 ? value : throw new ArgumentOutOfRangeException(nameof(SampleRows), value, "A kept page's rows are 1 or more.");
    }

    /// <summary>The most different words kept of a column (4,096); the weight of any further one is counted as others.</summary>
    /// <exception cref="ArgumentOutOfRangeException">Not positive.</exception>
    public int Words
    {
        get => _words;
        init => _words = value > 0 ? value : throw new ArgumentOutOfRangeException(nameof(Words), value, "A column's words are 1 or more.");
    }

    /// <summary>The most different numbers kept of a column's distribution (1,024): with more, it is told in steps twice as wide, again until they are fewer.</summary>
    /// <exception cref="ArgumentOutOfRangeException">Fewer than 2.</exception>
    public int Bins
    {
        get => _bins;
        init => _bins = value >= 2 ? value : throw new ArgumentOutOfRangeException(nameof(Bins), value, "A distribution's numbers are 2 or more.");
    }
}

/// <summary>
/// Gathers what measures say of pages into <see cref="PageStatistics"/>, a page at a time, in memory that does not grow with
/// their number. Pages added in the same order give the same statistics; not safe from several threads at once.
/// </summary>
public sealed class PageStatisticsBuilder
{
    private readonly PageStatisticsOptions _options;
    private readonly Gathered[] _measures;
    private readonly Dictionary<string, Group> _groups = new(StringComparer.Ordinal);
    private readonly Dictionary<string, double> _skipped = new(StringComparer.Ordinal);
    private readonly StringBuilder _key = new();
    private int _kept, _most;                                                  // pages kept whole, and the most of one group
    private long _pages;

    /// <summary>Statistics of <paramref name="measures"/>.</summary>
    /// <param name="measures">The measures whose rows are added, in the order they are given in.</param>
    /// <param name="options">What is kept; null for the defaults.</param>
    public PageStatisticsBuilder(IReadOnlyList<IPageMeasure> measures, PageStatisticsOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(measures);
        _options = options ?? new PageStatisticsOptions();
        _measures = [.. measures.Select(m => new Gathered(m, _options))];
        _most = _options.Samples;
    }

    /// <summary>The pages added so far.</summary>
    public long Pages => _pages;

    /// <summary>Adds a page: what each measure said of it, in the measures' order.</summary>
    /// <param name="page">The page's number among all pages (the seed chooses by it which are kept whole).</param>
    /// <param name="rows">Each measure's rows; the builder keeps them.</param>
    public void Add(long page, IReadOnlyList<MeasuredRows> rows)
    {
        ArgumentNullException.ThrowIfNull(rows);
        if (rows.Count != _measures.Length)
        {
            throw new ArgumentException($"A page has the rows of each of the {_measures.Length} measures, not {rows.Count}.", nameof(rows));
        }

        _pages++;
        for (int m = 0; m < _measures.Length; m++)
        {
            _measures[m].Add(rows[m]);
        }

        if (_options.Samples > 0)
        {
            Keep(page, rows);
        }
    }

    /// <summary>Counts <paramref name="count"/> files or pages left out for <paramref name="why"/> ("damaged file"; no file's name).</summary>
    public void Skip(string why, long count = 1)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(why);
        CollectionsMarshal.GetValueRefOrAddDefault(_skipped, why, out _) += count;
    }

    /// <summary>The statistics of the pages added so far.</summary>
    /// <param name="files">The files the inputs hold.</param>
    /// <param name="found">The pages they hold.</param>
    /// <param name="sources">The files' names, when they are wanted in the file; null for none.</param>
    public PageStatistics Build(long files = 0, long found = 0, IReadOnlyList<string>? sources = null)
    {
        var samples = new List<(ulong Order, PageSample Page)>();
        foreach (var group in _groups.Values)
        {
            foreach (var (order, rows) in group.Pages.UnorderedItems.Select(p => (p.Element.Order, p.Element.Rows)))
            {
                samples.Add((order, new PageSample((double)group.Count / group.Pages.Count, [.. rows.Select((r, m) => KeyValuePair.Create(_measures[m].Name, r))])));
            }
        }

        samples.Sort((a, b) => a.Order.CompareTo(b.Order));
        return new PageStatistics([.. _measures.Select(m => m.Build())], [.. samples.Select(s => s.Page)])
        {
            Pages = _pages, Found = Math.Max(found, _pages), Files = files, Seed = _options.Seed, Groups = _groups.Count, Sources = sources ?? [], Skipped = Heaviest(_skipped),
        };
    }

    private static List<MeasuredWord> Heaviest(Dictionary<string, double> words)
    {
        var list = words.Select(w => new MeasuredWord(w.Key, w.Value)).ToList();
        list.Sort((a, b) => b.Weight != a.Weight ? b.Weight.CompareTo(a.Weight) : string.CompareOrdinal(a.Word, b.Word));
        return list;
    }

    // Keeps the page whole when it is among the first of its kind, in an order the seed gives the pages. Every kind keeps as
    // many as the others, as far as it has them: when the places are full, the kinds with most give theirs up first.
    private void Keep(long page, IReadOnlyList<MeasuredRows> rows)
    {
        string key = Key(rows);
        if (!_groups.TryGetValue(key, out var group))
        {
            if (_groups.Count >= _options.Samples)
            {
                key = Rest;                                                    // more kinds than places: the new ones share one
            }

            if (!_groups.TryGetValue(key, out group))
            {
                if (_groups.Count >= _options.Samples)
                {
                    MergeRarest();
                    _groups.TryGetValue(key, out group);
                }

                if (group is null)
                {
                    _groups[key] = group = new Group();
                }
            }
        }

        group.Count++;
        ulong order = Order(_options.Seed, page);
        if (group.Pages.Count >= _most)
        {
            if (group.Pages.Peek().Order <= order)
            {
                return;
            }

            group.Pages.Dequeue();
            _kept--;
        }

        group.Pages.Enqueue((order, [.. rows.Select(Kept)]), ulong.MaxValue - order);     // the last in order comes out first
        _kept++;
        while (_kept > _options.Samples && _most > 1)
        {
            _most = Math.Min(_most, _groups.Values.Max(g => g.Pages.Count)) - 1;
            foreach (var one in _groups.Values)
            {
                for (; one.Pages.Count > _most && one.Pages.Count > 1; _kept--)
                {
                    one.Pages.Dequeue();
                }
            }

            _most = Math.Max(1, _most);
        }
    }

    // The place kinds share when there are more of them than places.
    private const string Rest = "\0";

    // Makes the shared place of two: the kind with the fewest pages goes into it.
    private void MergeRarest()
    {
        var (key, rarest) = _groups.OrderBy(g => g.Value.Count).ThenBy(g => g.Key, StringComparer.Ordinal).First();
        _groups.Remove(key);
        _groups[Rest] = rarest;
    }

    private string Key(IReadOnlyList<MeasuredRows> rows)
    {
        _key.Clear();
        for (int m = 0; m < _measures.Length; m++)
        {
            foreach (int column in _measures[m].Splitting)
            {
                _key.Append(m).Append('.').Append(column).Append('=');
                if (rows[m].Why is not null)
                {
                    _key.Append('?');
                }
                else
                {
                    var words = new SortedSet<string>(StringComparer.Ordinal);
                    for (int r = 0; r < rows[m].Count; r++)
                    {
                        words.Add(rows[m][r, column] is { IsWord: true } word ? word.Word : "?");
                    }

                    _key.AppendJoin('|', words);
                }

                _key.Append(';');
            }
        }

        return _key.ToString();
    }

    // A page's rows as they are kept: all, or the heaviest in their order.
    private MeasuredRows Kept(MeasuredRows rows)
    {
        if (rows.Count <= _options.SampleRows)
        {
            return rows;
        }

        var kept = new MeasuredRows(rows.Columns);
        var values = new MeasuredValue[rows.Columns.Count];
        foreach (int r in Enumerable.Range(0, rows.Count).OrderByDescending(rows.Weight).Take(_options.SampleRows).Order())
        {
            for (int c = 0; c < values.Length; c++)
            {
                values[c] = rows[r, c];
            }

            kept.Add(rows.Weight(r), values);
        }

        return kept;
    }

    /// <summary>
    /// A page's place in the order a seed gives the pages, the same for every run (SplitMix64): the first of any number of
    /// pages in it are a fair choice of them, whatever order they come in.
    /// </summary>
    public static ulong Order(int seed, long page)
    {
        ulong z = ((ulong)(uint)seed << 40) ^ (ulong)page;
        z += 0x9E3779B97F4A7C15UL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
        return z ^ (z >> 31);
    }

    // The pages of one kind: how many there were, and those kept.
    private sealed class Group
    {
        public long Count { get; set; }

        public PriorityQueue<(ulong Order, MeasuredRows[] Rows), ulong> Pages { get; } = new();
    }

    // One measure's rows, gathered.
    private sealed class Gathered
    {
        private static readonly MeasuredColumn PerPage = MeasuredColumn.Number("rows", "", 1, "rows a page");

        private readonly string _of;
        private readonly Column[] _columns;
        private readonly Column _rows;
        private readonly Dictionary<string, double> _unknown = new(StringComparer.Ordinal);
        private long _pages;
        private double _weight;

        public Gathered(IPageMeasure measure, PageStatisticsOptions options)
        {
            (Name, _of) = (measure.Name.ToLowerInvariant(), measure.Of);
            _columns = [.. measure.Columns.Select(c => new Column(c, options))];
            _rows = new Column(PerPage, options);
            Splitting = [.. Enumerable.Range(0, _columns.Length).Where(c => measure.Columns[c] is { Splits: true, Kind: MeasuredValueKind.Word })];
        }

        public string Name { get; }

        public int[] Splitting { get; }

        public void Add(MeasuredRows rows)
        {
            if (rows.Why is { } why)
            {
                CollectionsMarshal.GetValueRefOrAddDefault(_unknown, why, out _)++;
                return;
            }

            _pages++;
            _rows.Add(rows.Count, 1);
            for (int r = 0; r < rows.Count; r++)
            {
                double weight = rows.Weight(r);
                _weight += weight;
                for (int c = 0; c < _columns.Length; c++)
                {
                    _columns[c].Add(rows[r, c], weight);
                }
            }
        }

        public MeasureStatistics Build() => new(Name, _of, [.. _columns.Select(c => c.Build())], _rows.Build()) { Pages = _pages, Weight = _weight, Unknown = Heaviest(_unknown) };
    }

    // One column's values, gathered: numbers counted by their step (steps joined two by two when there are too many), words
    // by themselves.
    private sealed class Column(MeasuredColumn column, PageStatisticsOptions options)
    {
        private readonly Dictionary<string, double> _words = new(StringComparer.Ordinal), _unknown = new(StringComparer.Ordinal);
        private Dictionary<long, double> _bins = [];
        private int _joined;                                                   // a bin holds two to this power steps
        private double _weight, _without, _others, _least = double.PositiveInfinity, _most = double.NegativeInfinity, _mean, _spread;

        public void Add(MeasuredValue value, double weight)
        {
            if (value.IsNone)
            {
                _without += weight;
            }
            else if (value.Why is { } why)
            {
                CollectionsMarshal.GetValueRefOrAddDefault(_unknown, why, out _) += weight;
            }
            else if (value.IsWord)
            {
                _weight += weight;
                if (_words.Count >= options.Words && !_words.ContainsKey(value.Word))
                {
                    _others += weight;
                }
                else
                {
                    CollectionsMarshal.GetValueRefOrAddDefault(_words, value.Word, out _) += weight;
                }
            }
            else
            {
                double number = value.Number, before = number - _mean;
                _weight += weight;
                _mean += before * weight / _weight;
                _spread += weight * before * (number - _mean);
                (_least, _most) = (Math.Min(_least, number), Math.Max(_most, number));
                long step = (long)Math.Clamp(Math.Round(number / column.Step), -9e15, 9e15);
                CollectionsMarshal.GetValueRefOrAddDefault(_bins, step >> _joined, out _) += weight;
                while (_bins.Count > options.Bins)
                {
                    var wider = new Dictionary<long, double>(_bins.Count);
                    foreach (var (at, sum) in _bins)
                    {
                        CollectionsMarshal.GetValueRefOrAddDefault(wider, at >> 1, out _) += sum;
                    }

                    (_bins, _joined) = (wider, _joined + 1);
                }
            }
        }

        public ColumnStatistics Build()
        {
            bool numbers = column.Kind == MeasuredValueKind.Number && _weight > 0;
            double wide = Math.Pow(2, _joined);
            return new ColumnStatistics(column)
            {
                Weight = _weight, Without = _without, Unknown = Heaviest(_unknown), Words = Heaviest(_words), Others = _others,
                Least = numbers ? _least : 0, Most = numbers ? _most : 0, Mean = numbers ? _mean : 0, Deviation = numbers ? Math.Sqrt(Math.Max(0, _spread / _weight)) : 0,
                Bins = [.. _bins.OrderBy(b => b.Key).Select(b => new MeasuredBin(PageStatistics.Short((b.Key * wide + (wide - 1) / 2) * column.Step), b.Value))],
            };
        }
    }
}
