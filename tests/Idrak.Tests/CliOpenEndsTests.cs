// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.IO.Compression;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Idrak;
using Idrak.Abstraction.Formats;
using Idrak.Cli;
using Idrak.Cli.Commands.Run;
using Idrak.Cli.Shared;
using Idrak.Data;
using Idrak.Layers;
using Idrak.PluginTests;
using Idrak.Vision.Abstractions;

// What a run leaves when it ends early, and what it is told before it starts: answers and vectors written as they come,
// files named .gz packed as they say, damaged pages left out when asked, and refusals given before a model or data is read.
internal abstract partial class DesktopTests : Tests
{
    internal static readonly (string Name, Action<Device> Run)[] CliOpenEndsGroup =
    [
        ("packed files: what is written under a .gz name is gzip, whole after every flush, and reads back; a file is read by what it holds, whatever its name", PackedFilesRead),
        ("cli data: rows and texts written as .gz are packed and read back the same by every command; other packed endings are refused before the work", CliPackedRows),
        ("cli eval -o: each answer is in the file before the next is asked for, and a run that is cut off keeps them", CliEvalCut),
        ("cli embed -o: the file is whole after every batch, .npy and .json, and its bytes are those of all vectors written at once", CliEmbedBatches),
        ("cli predict --skip-damaged: damaged images are left out and named, the rest keep their rows and order, and the exit code is 4", CliPredictSkipDamaged),
        ("cli: what the command line and the data's first rows can settle is refused before a model is looked for", CliRefusedEarly),
        ("cli data dedupe and stats: a column no row has is refused and the file left as it was", CliUnknownColumns),
    ];

    private static void PackedFilesRead(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;
        }

        string folder = TempFolder("packed-files");
        try
        {
            string file = Path.Combine(folder, "a.txt.gz"), plain = Path.Combine(folder, "plain.txt.gz"), hidden = Path.Combine(folder, "hidden.txt");
            byte[] cut;
            using (var writer = PackedFiles.CreateText(file))
            {
                writer.Write("one\ntwo\n");
                writer.Flush();
                using (var open = new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.ReadWrite))
                {
                    cut = new byte[open.Length];
                    open.ReadExactly(cut);
                }

                writer.Write("three\n");
            }

            string early = Path.Combine(folder, "cut.gz");
            File.WriteAllBytes(early, cut);
            Check(PackedFiles.ReadAllText(early) == "one\ntwo\n", "what was flushed is a whole file");
            Check(PackedFiles.ReadLines(file).SequenceEqual(["one", "two", "three"]), "the lines of every piece");
            using (var gzip = new GZipStream(File.OpenRead(file), CompressionMode.Decompress))
            using (var reader = new StreamReader(gzip))
            {
                Check(reader.ReadToEnd() == "one\ntwo\nthree\n", "any gzip reader reads it");
            }

            using (var more = PackedFiles.CreateText(file, append: true))
            {
                more.Write("four\n");
            }

            Check(PackedFiles.ReadAllText(file) == "one\ntwo\nthree\nfour\n", "added to");
            File.WriteAllText(plain, "not packed\n");
            File.Copy(file, hidden);
            Check(PackedFiles.ReadAllText(plain) == "not packed\n" && PackedFiles.ReadAllText(hidden).StartsWith("one\n", StringComparison.Ordinal), "read by what they hold");
            File.WriteAllBytes(hidden, []);
            Check(PackedFiles.ReadAllText(hidden).Length == 0, "an empty file");
            Check(PackedFiles.EndingOf("a/b.JSONL.GZ") == ".gz" && PackedFiles.EndingOf("b.zst") == ".zst" && PackedFiles.EndingOf("a.gz/b.jsonl") is null, "the endings");
        }
        finally
        {
            Directory.Delete(folder, true);
        }
    }

    private static void CliPackedRows(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;
        }

        string folder = TempFolder("cli-packed-rows");
        try
        {
            string In(string name) => Path.Combine(folder, name);
            string rows = In("rows.jsonl");
            File.WriteAllLines(rows, Enumerable.Range(0, 200).Select(i => $$"""{"text":"row {{i}} \u0646\u0635","n":{{i}}}"""));
            foreach (string ending in new[] { "jsonl", "json", "csv", "tsv" })
            {
                string packed = In($"out.{ending}.gz"), open = In($"out.{ending}"), back = In($"back-{ending}.jsonl");
                Check(Cli("data", "convert", rows, packed).Exit == 0 && Cli("data", "convert", rows, open).Exit == 0, $"{ending}: converted");
                Check(File.ReadAllBytes(packed) is [0x1F, 0x8B, ..] && PackedFiles.ReadAllText(packed) == File.ReadAllText(open), $"{ending}: packed, and the same text");
                Check(Cli("data", "convert", packed, back).Exit == 0 && File.ReadLines(back).Count() == 200, $"{ending}: read back");
            }

            // A file of an earlier version: rows as they are, under a name that says packed.
            string early = In("early.jsonl.gz");
            File.Copy(rows, early);
            Check(Cli("data", "preview", early).Exit == 0, "plain rows under a .gz name");
            foreach (string[] line in new string[][] { ["data", "dedupe", In("out.jsonl.gz"), "-o", In("kept.jsonl.gz")], ["data", "sample", In("out.jsonl.gz"), "-n", "20", "-o", In("some.jsonl.gz")] })
            {
                var run = Cli(line);
                Check(run.Exit == 0 && File.ReadAllBytes(line[^1]) is [0x1F, 0x8B, ..], $"{line[1]}: {run.Err}");
            }

            string[] before = Left();
            foreach (string ending in new[] { ".zst", ".bz2", ".xz", ".br" })
            {
                var run = Cli("data", "convert", rows, In("no.jsonl" + ending));
                Check(run.Exit == ExitCodes.Usage && run.Err.Contains($"it is not written as {ending}", StringComparison.Ordinal), $"{ending}: exit {run.Exit}: {run.Err}");
            }

            // A program that goes through the file's bytes says so instead of reading the packed ones as text.
            var tokenizer = Cli("data", "tokenizer", In("out.jsonl.gz"), "-o", In("tokenizer"));
            Check(tokenizer.Exit == ExitCodes.Usage && tokenizer.Err.Contains("is packed (gzip)", StringComparison.Ordinal), $"a packed text for a tokenizer: {tokenizer.Exit}: {tokenizer.Err}");
            var vectors = Cli("embed", In("no-model"), "text", "-o", In("vectors.npy.gz"));
            Check(vectors.Exit == ExitCodes.Usage && !vectors.Err.Contains("no-model", StringComparison.Ordinal), $"vectors are not written packed: {vectors.Err}");
            foreach (string option in new[] { "-O", "--log" })
            {
                var run = Cli("data", "preview", rows, option, In("shown.txt.gz"));
                Check(run.Exit == ExitCodes.Usage && run.Err.Contains("it is not written packed", StringComparison.Ordinal), $"{option}: exit {run.Exit}: {run.Err}");
            }

            Check(Left().SequenceEqual(before), "nothing left behind");

            string[] Left() => [.. Directory.EnumerateFileSystemEntries(folder, "*", SearchOption.AllDirectories).Order(StringComparer.Ordinal)];
        }
        finally
        {
            Directory.Delete(folder, true);
        }
    }

    // An output that looks at a file whenever an answer is told, and ends the run at one of them.
    private sealed class AnswerWatcher(string file, int endAt) : StringWriter
    {
        public List<int> Kept { get; } = [];

        public override void WriteLine(string? value)
        {
            base.WriteLine(value);
            if (value is not null && value.Contains(": score ", StringComparison.Ordinal))
            {
                using var open = new StreamReader(new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.ReadWrite));
                Kept.Add(open.ReadToEnd().Split('\n', StringSplitOptions.RemoveEmptyEntries).Count(l => JsonNode.Parse(l) is JsonObject));
                if (Kept.Count == endAt)
                {
                    throw new InvalidDataException("the run is cut off here");
                }
            }
        }
    }

    private static void CliEvalCut(Device device)
    {
        string folder = TempFolder("cli-eval-cut");
        try
        {
            string set = Path.Combine(folder, "set.jsonl"), all = Path.Combine(folder, "all.jsonl"), cut = Path.Combine(folder, "cut.jsonl");
            File.WriteAllLines(set, Enumerable.Range(1, 5).Select(i => $$"""{"messages": [{"role": "user", "content": "What is {{i}} and {{i}}?"}, {"role": "assistant", "content": "{{2 * i}}"}]}"""));
            string[] line = ["eval", MeasureModel, set, "--max-tokens", "3", "--metric", "f1", "-v", "-d", device.ToString(), "--offline", "-o"];
            var watched = new AnswerWatcher(all, 0);
            Check(CommandLine.Run([.. line, all], watched, new StringWriter()) == 0 && watched.Kept.SequenceEqual([1, 2, 3, 4, 5]), $"each answer as it is given: {string.Join(", ", watched.Kept)}: {watched}");
            var ended = new AnswerWatcher(cut, 3);
            var said = new StringWriter();
            int exit = CommandLine.Run([.. line, cut], ended, said);
            Check(exit == 1 && said.ToString().Contains("The first 3 of 5 answers are in", StringComparison.Ordinal), $"a run cut off: exit {exit}: {said}");
            Check(File.ReadAllLines(cut).SequenceEqual(File.ReadAllLines(all)[..3]), "its answers are those of the whole run");
            Check(CommandLine.Run([.. line, all + ".gz"], new StringWriter(), new StringWriter()) == 0 && PackedFiles.ReadAllText(all + ".gz") == File.ReadAllText(all), "packed by its name");
        }
        finally
        {
            Directory.Delete(folder, true);
        }
    }

    private static void CliEmbedBatches(Device device)
    {
        string folder = TempFolder("cli-embed-batches");
        try
        {
            // Headers of one row less or more digits, and vectors of every kind of value.
            var random = new Random(5);
            foreach (var (count, size) in new[] { (1, 3), (9, 4), (10, 64), (101, 7) })
            {
                string[] texts = [.. Enumerable.Range(0, count).Select(i => $"text \"{i}\" \u0646\u0635")];
                float[][] vectors = [.. texts.Select(_ => Enumerable.Range(0, size).Select(_ => random.NextSingle() - 0.5f).ToArray())];
                string npy = Path.Combine(folder, $"v{count}.npy"), json = Path.Combine(folder, $"v{count}.json");
                using (var rows = new EmbedCommand.VectorFile(npy, "m", count))
                using (var document = new EmbedCommand.VectorFile(json, "m", count))
                {
                    int done = 0;
                    foreach (int[] batch in Enumerable.Range(0, count).Chunk(4))
                    {
                        rows.Write([.. batch.Select(i => texts[i])], [.. batch.Select(i => vectors[i])]);
                        document.Write([.. batch.Select(i => texts[i])], [.. batch.Select(i => vectors[i])]);
                        done += batch.Length;
                        byte[] now = Shared(npy);
                        Check(Encoding.ASCII.GetString(now, 10, 118).Contains($"'shape': ({done}, {size})", StringComparison.Ordinal) && now.Length == 128 + done * size * 4, $"{done} of {count} rows: a whole .npy");
                        var items = JsonNode.Parse(Shared(json))!["embeddings"]!.AsArray();
                        Check(items.Count == done && (string?)items[^1]!["text"] == texts[done - 1] && (float)items[^1]!["vector"]![size - 1]! == vectors[done - 1][size - 1], $"{done} of {count} texts: a whole document");
                    }
                }

                var at = new ArrayBufferWriter<byte>();
                using (var writer = new Utf8JsonWriter(at))
                {
                    writer.WriteStartObject();
                    writer.WriteString("model", "m");
                    writer.WriteNumber("dimensions", size);
                    writer.WriteStartArray("embeddings");
                    for (int i = 0; i < count; i++)
                    {
                        writer.WriteStartObject();
                        writer.WriteString("text", texts[i]);
                        writer.WriteStartArray("vector");
                        vectors[i].ToList().ForEach(writer.WriteNumberValue);
                        writer.WriteEndArray();
                        writer.WriteEndObject();
                    }

                    writer.WriteEndArray();
                    writer.WriteEndObject();
                }

                Check(File.ReadAllBytes(json).AsSpan().SequenceEqual(at.WrittenSpan), $"{count} texts: the bytes of one document written at once");
            }

            // The command: five texts in batches of two, as in one.
            string[] line = ["embed", CliModel, "a", "b b", "c", "d d d", "e", "-d", device.ToString(), "--offline", "-o"];
            foreach (string name in new[] { "x.npy", "x.json" })
            {
                string file = Path.Combine(folder, name);
                var run = Cli([.. line, file, "--batch-size", "2"]);
                Check(run.Exit == 0, $"{name}: {run.Err}");
            }

            var printed = Cli([.. line[..^1], "--batch-size", "2"]);
            var given = JsonNode.Parse(printed.Out)!["embeddings"]!.AsArray();
            var written = JsonNode.Parse(File.ReadAllText(Path.Combine(folder, "x.json")))!["embeddings"]!.AsArray();
            Check(JsonNode.DeepEquals(given, written) && written.Count == 5, "the vectors printed are those written");

            static byte[] Shared(string path)
            {
                using var open = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
                byte[] bytes = new byte[open.Length];
                open.ReadExactly(bytes);
                return bytes;
            }
        }
        finally
        {
            Directory.Delete(folder, true);
        }
    }

    private static void CliPredictSkipDamaged(Device device)
    {
        string d = device.ToString(), folder = TempFolder("cli-predict-skip");
        ImageFamilyPlugin.Unregister();
        ImageModelFamilies.Register(new TestLineFamily());
        try
        {
            int[] damaged = [1, 5, 6, 12];                                     // the first, two together, the last
            string pages = Pages(Path.Combine(folder, "pages"), Enumerable.Range(1, 12).Select(s => (40, 30, damaged.Contains(s) ? 0 : s)));
            string none = Path.Combine(pages, $"p-0002{PageCodec.Ending}");
            File.WriteAllText(none, "no page at all");                         // and one no codec knows
            string good = Path.Combine(folder, "good");
            Directory.CreateDirectory(good);
            string[] bad = [.. damaged.Select(s => $"p-{s - 1:0000}{PageCodec.Ending}"), Path.GetFileName(none)];
            foreach (string file in Directory.GetFiles(pages).Where(f => !bad.Contains(Path.GetFileName(f))))
            {
                File.Copy(file, Path.Combine(good, Path.GetFileName(file)));
            }

            string broken = Pages(Path.Combine(folder, "broken"), [(40, 30, 0), (40, 30, 0)]);
            foreach (var (what, model, options, saves) in PredictModels(folder).Append(("package", [Halves(folder)], [], null)))
            {
                Counting(measure: false, _ =>
                {
                    string Out(string name) => Path.Combine(folder, $"{what}-{name}{(saves is null ? ".jsonl" : "")}");
                    string[] line = [.. model, .. options, .. what == "package" ? Array.Empty<string>() : ["--batch", "3"], "-d", d];
                    var left = TrainCli(["predict", .. line, pages, "-o", Out("left"), "--skip-damaged", "-j"]);
                    Check(left.Code == ExitCodes.Partial && left.Err.Contains("5 images could not be read and were left out:", StringComparison.Ordinal), $"{what}: exit {left.Code}: {left.Err}");
                    var named = JsonNode.Parse(left.Out)!["left_out"]!.AsArray();
                    Check(named.Select(n => Path.GetFileName((string)n!["file"]!)).SequenceEqual(bad.Order(StringComparer.Ordinal)) && named.All(n => ((string)n!["why"]!).Length > 0), $"{what}: named in order: {named.ToJsonString()}");
                    var clean = TrainCli(["predict", .. line, good, "-o", Out("good"), "--skip-damaged", "-j"]);
                    Check(clean.Code == 0 && JsonNode.Parse(clean.Out)!["left_out"] is null, $"{what}: none damaged: exit {clean.Code}: {clean.Err}");
                    if (saves is null)
                    {
                        string Rows(string name, string of) => File.ReadAllText(Out(name)).Replace(JsonEncodedText.Encode(of).ToString(), "", StringComparison.Ordinal);
                        Check(Rows("left", pages) == Rows("good", good), $"{what}: the rows of the good ones, in order");
                    }
                    else
                    {
                        string[] Files(string name) => [.. Directory.GetFiles(Out(name)).Select(f => Path.GetFileName(f)!).Order(StringComparer.Ordinal)];
                        Check(Files("left").SequenceEqual(Files("good")) && Files("good").Length > 0, $"{what}: the files of the good ones");
                    }

                    // Without the option it ends there, as before; with nothing readable it fails.
                    Check(TrainCli(["predict", .. line, broken]).Code == ExitCodes.Failed, $"{what}: a damaged image ends the run");
                    var nothing = TrainCli(["predict", .. line, broken, "--skip-damaged"]);
                    Check(nothing.Code == ExitCodes.Failed && nothing.Err.Contains("2 images could not be read", StringComparison.Ordinal), $"{what}: every image damaged: exit {nothing.Code}: {nothing.Err}");
                    return 0;
                });
            }

            // Documents: one that is damaged as a whole is one thing left out, the pages of the other are all there.
            string report = DocumentFile(folder, "report.pdf", DocumentBytes(b =>
            {
                for (int i = 0; i < 3; i++)
                {
                    DocumentScan(b.AddPage(60, 80));
                }
            }));
            string torn = Path.Combine(folder, "torn.pdf"), rows = Path.Combine(folder, "documents.jsonl");
            File.WriteAllText(torn, "%PDF-1.7\nnothing of a document");
            string[] classes = [.. PredictModels(folder).First(m => m.What == "classes").Model, "--top", "1", "-d", d, "-o", rows];
            var some = TrainCli(["predict", .. classes, torn, report, "--skip-damaged"]);
            Check(some.Code == ExitCodes.Partial && some.Err.Contains("torn.pdf", StringComparison.Ordinal) && File.ReadAllLines(rows).Length == 3, $"a damaged document: exit {some.Code}: {some.Err}");
            Check(TrainCli(["predict", .. classes, torn, report]).Code != 0, "without the option it is refused");
        }
        finally
        {
            ImageFamilyPlugin.Unregister();
            ImageModelFamilies.Unregister(LineFamily);
            Directory.Delete(folder, true);
        }
    }

    private static void CliRefusedEarly(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;
        }

        string folder = TempFolder("cli-refused-early");
        try
        {
            string In(string name) => Path.Combine(folder, name);
            string nowhere = In("no-such-model"), text = In("text.txt"), chats = In("chats.jsonl"), other = In("other.jsonl");
            File.WriteAllText(text, "A few words to read.\n");
            File.WriteAllText(chats, """{"messages": [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hello."}]}""" + "\n");
            File.WriteAllLines(other, ["{\"a\": 1}", "{\"a\": 2}"]);

            // The model is not there either, and is not what is complained of: it was not looked for yet.
            void Refused(string says, params string[] line)
            {
                var run = Cli([.. line, "--offline"]);
                string all = run.Err + run.Out;
                Check(run.Exit is 1 or 2 && all.Contains(says, StringComparison.Ordinal) && !all.Contains("no-such-model", StringComparison.Ordinal), $"{string.Join(' ', line[..2])}: exit {run.Exit}: {all}");
            }

            Refused("--max-tokens needs", "perplexity", nowhere, text, "--max-tokens", "1");
            Refused("--window needs", "perplexity", nowhere, text, "--window", "1");
            Refused("--max-length and --batch-size need", "embed", nowhere, "text", "--max-length", "0");
            Refused("--tokens needs", "quantize", nowhere, "-w", "int8", "--tokens", "1");
            Refused("does not exist", "quantize", nowhere, "-w", "int8", "--text", In("none.txt"));
            Refused("--context and --batch need", "memory", nowhere, "--batch", "0");
            Refused("no keyword index", "rag", "index", folder, "--keywords", "none", "-o", In("x.idx"));
            Refused("add --model MODEL", "rag", "index", folder, "--vectors", "int8", "-o", In("x.idx"));
            Refused("nothing to train on", "tune", nowhere, "-d", "cpu", "--data", other, "-o", In("adapter"));
            Refused("none.jsonl", "tune", nowhere, "-d", "cpu", "--data", In("none.jsonl"), "-o", In("adapter"));
            Refused("none.jsonl", "tune", nowhere, "-d", "cpu", "--data", chats, "--eval", In("none.jsonl"), "-o", In("adapter"));

            // The teacher's data that is not there, before the teacher is loaded: a model that is there, whose weights are not.
            string hollow = Directory.CreateDirectory(In("hollow")).FullName;
            File.Copy(Path.Combine(CliModel, "config.json"), Path.Combine(hollow, "config.json"));
            Refused("none.jsonl", "distill", "--teacher", hollow, "--student", hollow, "--data", In("none.jsonl"), "--generate", "-o", In("gone"));

            // A student's option that is none is told before its teacher is asked for answers.
            Refused("--epochs needs a whole number, not 'many'", "distill", "--teacher", nowhere, "--student", nowhere, "--data", chats, "--generate", "--epochs", "many", "-o", In("student"));

            // Training: names and options of a network that would be built, and data that would be read.
            string network = In("net.json"), table = In("rows.csv");
            File.WriteAllText(network, Network.Image(1, 8, 8).Flatten().Linear(2).ToJson().ToJsonString());
            File.WriteAllText(table, "a,b\n1,2\n3,4\n");
            Refused("--optimizer none", "train", network, "--data", In("no-data"), "--loss", "focal", "--optimizer", "none", "-o", In("m.ikm"));
            Refused("--augment", "train", network, "--data", In("no-data"), "--augment", "spin-and-fly", "-o", In("m.ikm"));
            Refused("--matcher is for detectors", "train", network, "--data", In("no-data"), "--task", "classify", "--matcher", "task-aligned", "-o", In("m.ikm"));
            Refused("needs evaluation data", "train", network, "--data", In("no-data"), "--best", "accuracy", "--validation", "0", "-o", In("m.ikm"));
            Refused("no such file or folder", "train", network, "--data", In("no-data"), "--augment", "flip", "-o", In("m.ikm"));
            Check(!File.Exists(In("m.ikm")) && !Directory.Exists(In("adapter")) && !Directory.Exists(In("student")), "nothing is left behind");
        }
        finally
        {
            Directory.Delete(folder, true);
        }
    }

    private static void CliUnknownColumns(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;
        }

        string folder = TempFolder("cli-unknown-columns");
        try
        {
            string file = Path.Combine(folder, "rows.jsonl");
            File.WriteAllLines(file, ["{\"text\":\"one\"}", "{\"text\":\"two\"}", "{\"text\":\"two\",\"more\":1}"]);
            byte[] before = File.ReadAllBytes(file);
            foreach (string[] line in new string[][] { ["data", "dedupe", file, "--by", "txet", "-y"], ["data", "dedupe", file, "--by", "text,txet", "-y"], ["data", "stats", file, "--column", "txet"],
                ["data", "split", file, "-t", "txet"], ["data", "sample", file, "-n", "1", "-t", "txet"] })
            {
                var run = Cli(line);
                Check(run.Exit == ExitCodes.Usage && run.Err.Contains("has the column 'txet'", StringComparison.Ordinal) && File.ReadAllBytes(file).AsSpan().SequenceEqual(before), $"{string.Join(' ', line[1..])}: exit {run.Exit}: {run.Err}");
            }

            // A column only some rows have is one.
            Check(Cli("data", "dedupe", file, "--by", "text,more", "-y").Exit == 0 && File.ReadAllLines(file).Length == 3, "rows told apart by a column some have");
            Check(Cli("data", "dedupe", file, "--by", "text", "-y").Exit == 0 && File.ReadAllLines(file).Length == 2, "one row of each text");
        }
        finally
        {
            Directory.Delete(folder, true);
        }
    }
}
