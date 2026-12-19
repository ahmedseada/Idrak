// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;
using Idrak;
using Idrak.Data;
using Idrak.Data.Abstractions;

// Dataset plug-ins: file formats, sources and Parquet codecs of one's own, handed to a reading, a spec or a recipe.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] DatasetPluginGroup =
    [
        ("dataset plug-ins: a file format handed over is chosen by extension, in folders and by name in recipes", DatasetCustomFormat),
        ("dataset plug-ins: a source handed over opens its prefix, with its own options, before the library's", DatasetCustomSource),
        ("dataset plug-ins: a Parquet codec handed over decompresses the pages of its codec id", DatasetCustomCodec),
    ];

    // ".lines" files: each line a row {"line", "number"}.
    internal sealed class LinesFormat : IDataFileFormat
    {
        public int Reads { get; private set; }

        public string Name => "Lines";

        public IReadOnlyCollection<string> Extensions => [".lines"];

        public IEnumerable<JsonObject> Read(Func<Stream> open, string path, ReadOptions options)
        {
            Reads++;
            using var reader = new StreamReader(open());
            int number = 0;
            while (reader.ReadLine() is { } line)
            {
                yield return new JsonObject { ["line"] = line, ["number"] = ++number };
            }
        }
    }

    internal static void DatasetCustomFormat(Device device)
    {
        _ = device;
        string folder = Path.Combine(Path.GetTempPath(), $"idrak-plugin-format-{Guid.NewGuid():N}");
        Directory.CreateDirectory(folder);
        var lines = new LinesFormat();
        var csv = DataFiles.FormatNamed("Csv");
        var handed = new ReadOptions { FileFormats = [lines] };
        try
        {
            File.WriteAllText(Path.Combine(folder, "a.lines"), "first\nsecond\n");
            File.WriteAllText(Path.Combine(folder, "b.txt"), "x\ny\nz\n");
            Check(DataFiles.FormatFor("a.lines") is null, "not known when it is not handed over");
            Check(DataFiles.FormatFor("A.LINES.gz", own: [lines]) == lines, "handed over and found by extension");
            Check(DataFiles.FormatOf("a.lines") is null, "a format of one's own has no DataFormat value");

            var rows = DatasetRows.FromFile(Path.Combine(folder, "a.lines"), handed).ToList();
            Check(rows.Count == 2 && (string)rows[1]["line"]! == "second" && (int)rows[1]["number"]! == 2, "read by the format handed over");

            var inFolder = DatasetRows.FromFolder(folder, "*.lines", handed).ToList();
            Check(inFolder.Count == 2, $"folders include the format handed over: {inFolder.Count} rows");

            var named = DatasetSpec.Parse(Path.Combine(folder, "b.txt") + "?format=lines").Open(formats: [lines]).ToList();
            Check(named.Count == 3 && (int)named[2]["number"]! == 3, "a recipe chooses the format by its name");
            var forced = DatasetRows.FromFile(Path.Combine(folder, "b.txt"), new ReadOptions { FileFormat = lines }).ToList();
            Check(forced.Count == 3 && forced[0]["line"] is not null, "ReadOptions.FileFormat chooses it");

            // Replacing a library format: the enum value and the extension both reach the replacement.
            var counted = new CountingFormat(csv);
            var replaced = new ReadOptions { FileFormats = [counted] };
            File.WriteAllText(Path.Combine(folder, "c.csv"), "a,b\n1,2\n");
            var csvRows = DatasetRows.FromFile(Path.Combine(folder, "c.csv"), replaced).ToList();
            _ = DataFiles.ReadStream(() => new MemoryStream("a\n1\n"u8.ToArray()), "t.csv", DataFormat.Csv, replaced).ToList();
            Check(counted.Reads == 2 && csvRows.Count == 1 && (long)csvRows[0]["b"]! == 2, $"a replaced library format is used ({counted.Reads} reads)");
            Check(string.Join(",", DataFiles.Formats.Select(f => f.Name)) == "JsonLines,Json,Csv,Tsv,Parquet,Text,Code", "the library's formats, in order");
        }
        finally
        {
            Directory.Delete(folder, true);
        }

        Check(DataFiles.FormatFor("a.lines") is null && DataFiles.FormatNamed("Csv") == csv && DataFiles.FormatFor("c.csv") == csv, "the library's own are as they were");
    }

    internal sealed class CountingFormat(IDataFileFormat inner) : IDataFileFormat
    {
        public int Reads { get; private set; }

        public string Name => inner.Name;

        public IReadOnlyCollection<string> Extensions => inner.Extensions;

        public DataFileKind Kind => inner.Kind;

        public IEnumerable<JsonObject> Read(Func<Stream> open, string path, ReadOptions options)
        {
            Reads++;
            return inner.Read(open, path, options);
        }
    }

    // "test:name" serves files from one local folder, with its own option "shout" (upper-cases the text column).
    internal sealed class FolderSource(string folder) : IDatasetSource
    {
        public string Name => "test";

        public IReadOnlyCollection<string> Options => ["shout"];

        public bool CanOpen(string source) => source.StartsWith("test:", StringComparison.OrdinalIgnoreCase);

        public IDatasetRows Open(DatasetSpec spec, ReadOptions options, IDownloader? downloader)
        {
            var data = DatasetRows.FromFile(Path.Combine(folder, spec.Source[5..]), options);
            return spec.Options.TryGetValue("shout", out var shout) && shout == "true"
                ? DatasetRows.FromRows(data.Select(r => { r["text"] = ((string)r["text"]!).ToUpperInvariant(); return r; }))
                : data;
        }
    }

    internal static void DatasetCustomSource(Device device)
    {
        _ = device;
        string folder = Path.Combine(Path.GetTempPath(), $"idrak-plugin-source-{Guid.NewGuid():N}");
        Directory.CreateDirectory(folder);
        try
        {
            File.WriteAllText(Path.Combine(folder, "rows.jsonl"), "{\"text\":\"one\"}\n{\"text\":\"two\"}\n{\"text\":\"three\"}\n");
            IDatasetSource[] sources = [new FolderSource(folder)];
            Check(Idrak.Data.DatasetSources.For("TEST:rows.jsonl", sources)?.Name == "test" && Idrak.Data.DatasetSources.For("test:rows.jsonl") is null, "handed over, asked first");

            var rows = DatasetSpec.Parse("test:rows.jsonl?skip=1&shout=true").Open(sources: sources).ToList();
            Check(rows.Count == 2 && (string)rows[0]["text"]! == "TWO", "opened by the source handed over, with its own option and the common ones");
            try
            {
                _ = DatasetSpec.Parse("test:rows.jsonl?loud=true").Open(sources: sources);
                Check(false, "an unknown option should be refused");
            }
            catch (ArgumentException ex)
            {
                Check(ex.Message.Contains("shout", StringComparison.Ordinal), $"the source's options are listed as known: {ex.Message}");
            }

            try
            {
                _ = DatasetSpec.Parse(Path.Combine(folder, "rows.jsonl") + "?shout=true").Open(sources: sources);
                Check(false, "another source's option should be refused");
            }
            catch (ArgumentException)
            {
            }

            var recipe = new DatasetRecipe { Sources = [DatasetSpec.Parse("test:rows.jsonl")], Shuffle = false, DataSources = sources };
            var (train, _) = recipe.Build();
            Check(train.Count() == 3, "recipes use the source handed over");
        }
        finally
        {
            Directory.Delete(folder, true);
        }

        Check(string.Join(",", Idrak.Data.DatasetSources.Library.Select(s => s.Name)) == "hf,github,kaggle,zenodo,http,folder,file", "the library's sources, in order");
    }

    internal sealed class CountingCodec(IParquetCodec inner) : IParquetCodec
    {
        public int Pages { get; private set; }

        public int Id => inner.Id;

        public string Name => inner.Name;

        public byte[] Decompress(ReadOnlySpan<byte> input, int uncompressedSize)
        {
            Pages++;
            return inner.Decompress(input, uncompressedSize);
        }
    }

    internal sealed class RefusingCodec : IParquetCodec
    {
        public int Id => 6;

        public string Name => "Zstandard";

        public byte[] Decompress(ReadOnlySpan<byte> input, int uncompressedSize) => throw new InvalidOperationException("refusing codec called");
    }

    internal static void DatasetCustomCodec(Device device)
    {
        _ = device;
        var snappy = ParquetFile.CodecOf(1);
        string Rows(string name, IReadOnlyList<IParquetCodec> codecs) =>
            string.Join("\n", DatasetRows.FromFile(TestData($"parquet/{name}.parquet"), new ReadOptions { ParquetCodecs = codecs }).Select(r => r.ToJsonString()));
        string before = Rows("snappy-v1", []);
        var counting = new CountingCodec(snappy);
        {
            Check(ParquetFile.CodecOf(1, [counting]) == counting && ParquetFile.CodecOf(1) == snappy, "one's own codec over the library's (which stays behind it)");
            Check(Rows("snappy-v1", [counting]) == before, "rows unchanged through the wrapper");
            Check(counting.Pages > 0, $"the codec handed over decompressed {counting.Pages} pages");

            try
            {
                _ = Rows("zstd", [new RefusingCodec()]);
                Check(false, "the zstd file should reach the codec handed over");
            }
            catch (InvalidOperationException ex)
            {
                Check(ex.Message == "refusing codec called", "a codec id handed over from outside is dispatched to");
            }
        }

        Check(string.Join(",", new[] { 0, 1, 2, 4, 7 }.Select(id => ParquetFile.CodecOf(id).Id)) == "0,1,2,4,7" && ParquetFile.CodecOf(1) == snappy, "the library's codecs");
        try
        {
            _ = DatasetRows.FromFile(TestData("parquet/zstd.parquet")).ToList();
            Check(false, "zstd should be refused again");
        }
        catch (NotSupportedException ex)
        {
            Check(ex.Message.Contains("Zstandard", StringComparison.Ordinal), "zstd explained");
        }
    }
}
