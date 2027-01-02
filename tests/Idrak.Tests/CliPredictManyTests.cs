// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Text;
using System.Text.Json.Nodes;
using Idrak;
using Idrak.Cli;
using Idrak.Cli.Commands.Run;
using Idrak.Cli.Commands.Train;
using Idrak.Cli.Shared;
using Idrak.Data;
using Idrak.Inference;
using Idrak.Layers;
using Idrak.Onnx;
using Idrak.PluginTests;
using Idrak.Text.Generation;
using Idrak.Vision;
using Idrak.Vision.Abstractions;

// Predicting any number of pages: each read, predicted, written and let go, rows in the pages' order as they come, and
// everything that can be refused refused before the first page. The pages are of a made-up format whose codec counts how
// often it reads and how much is alive in memory at each reading; what every command says it writes is asked of all of them.
internal abstract partial class DesktopTests : Tests
{
    internal static readonly (string Name, Action<Device> Run)[] CliPredictManyGroup =
    [
        ("cli predict: many pages take the memory of a few: what is alive does not grow with their number, for masks, feature vectors, boxes, classes and a package's rows", CliPredictManyMemory),
        ("cli predict: rows are written in the pages' order as they come, whatever sizes the pages have: a run that fails on the way keeps what it had and says how much, and one that fails at once leaves an older file as it was", CliPredictManyCut),
        ("cli predict: what can be refused is refused before a page is read: an ending nothing writes, a file where a folder goes, options that do not go together, a page no codec reads, no pages, a document past its limits", CliPredictManyRefusals),
        ("cli: every command that writes something says what, and refuses a place that cannot be written before it works, leaving nothing behind", CliOutputsChecked),
        ("cli: rows written one after another are the same bytes as all at once (.jsonl, .json, .csv, .tsv), and the file is whole after every flush", CliRowWriter),
        ("cli predict: batches are of one size, the page that has waited longest in the next one, each size's pages in order, and no more pages asked for than the batch needs", CliPictureBatches),
        ("vision: masks and boxes of images given one by one are those of the images given together, each image let go before the next is asked for", VisionOneByOne),
    ];

    // A format of pages: "PAGE", the width, the height, and a seed for what is on it (0: a page that is damaged).
    private sealed class PageCodec(bool measure) : IImageCodec
    {
        public const string Ending = ".page";

        public int Read { get; private set; }

        public long Most { get; private set; }

        public string Name => "counting-pages";

        public IReadOnlyCollection<string> Extensions { get; } = [Ending];

        public static byte[] Page(int width, int height, int seed)
        {
            var file = new byte[16];
            "PAGE"u8.CopyTo(file);
            BinaryPrimitives.WriteInt32LittleEndian(file.AsSpan(4), width);
            BinaryPrimitives.WriteInt32LittleEndian(file.AsSpan(8), height);
            BinaryPrimitives.WriteInt32LittleEndian(file.AsSpan(12), seed);
            return file;
        }

        public ImageInfo? ReadInfo(ReadOnlySpan<byte> header) => header.Length >= 16 && header[..4].SequenceEqual("PAGE"u8)
            ? new ImageInfo(BinaryPrimitives.ReadInt32LittleEndian(header[4..]), BinaryPrimitives.ReadInt32LittleEndian(header[8..]), 1, Name) : null;

        public ImageData Decode(ReadOnlySpan<byte> file)
        {
            Read++;
            if (measure)
            {
                Most = Math.Max(Most, GC.GetTotalMemory(forceFullCollection: true));
            }

            var info = ReadInfo(file)!.Value;
            int seed = BinaryPrimitives.ReadInt32LittleEndian(file[12..]);
            if (seed == 0)
            {
                throw new InvalidDataException("the page is damaged");
            }

            var random = new Random(seed);
            var pixels = new float[info.Width * info.Height];
            for (int i = 0; i < pixels.Length; i++)
            {
                pixels[i] = random.NextSingle();
            }

            return new ImageData(pixels, 1, info.Height, info.Width);
        }
    }

    // A folder of pages: as many as sizes, a seed for each.
    private static string Pages(string folder, IEnumerable<(int Width, int Height, int Seed)> pages)
    {
        Directory.CreateDirectory(folder);
        int n = 0;
        foreach (var (width, height, seed) in pages)
        {
            File.WriteAllBytes(Path.Combine(folder, $"p-{n++:0000}{PageCodec.Ending}"), PageCodec.Page(width, height, seed));
        }

        return folder;
    }

    private static T Counting<T>(bool measure, Func<PageCodec, T> run)
    {
        var codec = new PageCodec(measure);
        ImageCodecs.Register(codec);
        try
        {
            return run(codec);
        }
        finally
        {
            ImageCodecs.Unregister(codec.Name);
        }
    }

    private static string Halves(string folder)
    {
        string package = Path.Combine(folder, "halves.ikm");
        using var network = Network.Image(1, 8, 8).OnDevice(Device.Cpu).Seed(3).Flatten().Linear(2).Build();
        using var predictor = Predictor.For(network).InputShape(1, 8, 8).Softmax().Classes(["left", "right"]).Build();
        predictor.Save(package);
        return package;
    }

    private static void CliPredictManyMemory(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;                                                            // what is measured is this process's own memory
        }

        string folder = TempFolder("cli-predict-many");
        ImageFamilyPlugin.Unregister();
        try
        {
            const int Side = 400, Few = 12, Many = 72;                         // a page's pixels take 640 kB, and its mask as much
            string few = Pages(Path.Combine(folder, "few"), Enumerable.Range(1, Few).Select(s => (Side, Side, s)));
            string many = Pages(Path.Combine(folder, "many"), Enumerable.Range(1, Many).Select(s => (Side, Side, s)));
            var models = PredictModels(folder).Where(m => m.What != "lines").Append(("package", [Halves(folder)], [], null));
            foreach (var (what, model, options, saves) in models)
            {
                long Alive(string pages)
                {
                    string output = Path.Combine(folder, $"{what}-{Path.GetFileName(pages)}{(saves is null ? ".csv" : "")}");
                    string[] batch = what == "package" ? [] : ["--batch", "4"];
                    return Counting(measure: true, codec =>
                    {
                        var run = TrainCli(["predict", .. model, pages, .. options, .. batch, "-o", output, "-d", "cpu"]);
                        Check(run.Code == 0 && codec.Read == Directory.GetFiles(pages).Length, $"{what}: exit {run.Code}, {codec.Read} pages read: {run.Err}");
                        return codec.Most;
                    });
                }

                _ = Alive(few);                                                // what a first run loads and keeps is no page's
                long alive = Alive(few), more = Alive(many) - alive;
                Console.WriteLine($"    {what}: {alive / 1024:N0} kB alive at most over {Few} pages, {more / 1024:N0} kB more over {Many}");
                Check(more < Side * Side * sizeof(float) * 2, $"{what}: {more:N0} bytes more alive over {Many} pages than over {Few}; a page's pixels take {Side * Side * sizeof(float):N0}");
            }
        }
        finally
        {
            ImageFamilyPlugin.Unregister();
            Directory.Delete(folder, true);
        }
    }

    private static void CliPredictManyCut(Device device)
    {
        string d = device.ToString(), folder = TempFolder("cli-predict-cut"), plugin = ImagePluginPath;
        ImageFamilyPlugin.Unregister();
        try
        {
            (int, int)[] sizes = [(40, 30), (24, 24), (70, 20)];
            string whole = Pages(Path.Combine(folder, "whole"), Enumerable.Range(1, 20).Select(s => (sizes[s % 3].Item1, sizes[s % 3].Item2, s)));
            string broken = Pages(Path.Combine(folder, "broken"), Enumerable.Range(1, 20).Select(s => (sizes[s % 3].Item1, sizes[s % 3].Item2, s == 14 ? 0 : s)));
            string bad = Pages(Path.Combine(folder, "bad"), [(40, 30, 0), (40, 30, 2)]);
            string[] model = ["-P", plugin, Path.Combine(TestData("image-families"), "tiny-resnet"), "--top", "2", "--batch", "3", "-d", d];
            Counting(measure: false, _ =>
            {
                foreach (string ending in new[] { "csv", "tsv", "json", "jsonl" })
                {
                    string all = Path.Combine(folder, "all." + ending), cut = Path.Combine(folder, "cut." + ending);
                    Check(TrainCli(["predict", .. model, whole, "-o", all]).Code == 0, $"{ending}: the whole run");
                    var run = TrainCli(["predict", .. model, broken, "-o", cut]);
                    Check(run.Code == 1 && run.Err.Contains("the page is damaged", StringComparison.Ordinal) && run.Err.Contains("The predictions of the first 12 of 20 images are in", StringComparison.Ordinal), $"{ending}: a run cut off: {run.Code} {run.Err}");
                    string[] expected = Names(all, ending, "whole"), kept = Names(cut, ending, "broken");
                    Check(expected.Length == 20 && kept.Length == 12 && kept.SequenceEqual(expected[..12]), $"{ending}: the rows kept: {string.Join(", ", kept)}");

                    // Nothing was predicted: the file that was there stays.
                    byte[] before = File.ReadAllBytes(all);
                    Check(TrainCli(["predict", .. model, bad, "-o", all]).Code == 1 && File.ReadAllBytes(all).AsSpan().SequenceEqual(before), $"{ending}: an older file is left as it was");
                }

                return 0;
            });

            // A row's page, of every row, from a file that must be whole.
            string[] Names(string file, string ending, string of)
            {
                string text = File.ReadAllText(file);
                var names = ending switch
                {
                    "json" => JsonNode.Parse(text)!.AsArray().Select(r => (string)r!["file"]!),
                    "jsonl" => text.Split('\n', StringSplitOptions.RemoveEmptyEntries).Select(l => (string)JsonNode.Parse(l)!["file"]!),
                    _ => text.ReplaceLineEndings("\n").Split('\n', StringSplitOptions.RemoveEmptyEntries).Skip(1).Select(l => l[..l.IndexOf(ending == "csv" ? ',' : '\t')]),
                };
                return [.. names.Select(n => Path.GetRelativePath(Path.Combine(folder, of), n))];
            }
        }
        finally
        {
            ImageFamilyPlugin.Unregister();
            Directory.Delete(folder, true);
        }
    }

    private static void CliPredictManyRefusals(Device device)
    {
        string d = device.ToString(), folder = TempFolder("cli-predict-refusals");
        ImageFamilyPlugin.Unregister();
        try
        {
            string pages = Pages(Path.Combine(folder, "pages"), Enumerable.Range(1, 5).Select(s => (40, 30, s))), empty = Directory.CreateDirectory(Path.Combine(folder, "empty")).FullName;
            string broken = Pages(Path.Combine(folder, "broken"), Enumerable.Range(1, 5).Select(s => (40, 30, s)));
            File.WriteAllText(Path.Combine(broken, $"p-0004{PageCodec.Ending}"), "no page at all");
            string file = Path.Combine(folder, "a-file");
            File.WriteAllText(file, "here before");
            var models = PredictModels(folder).ToDictionary(m => m.What, m => m.Model);
            models["package"] = [Halves(folder)];
            string table = Path.Combine(folder, "rows.jsonl"), package = Path.Combine(folder, "numbers.ikm");
            using (var network = Network.Input(2).OnDevice(Device.Cpu).Seed(4).Linear(1).Build())
            using (var predictor = Predictor.For(network).InputShape(2).Build())
            {
                predictor.Save(package);
            }

            File.WriteAllText(table, "{\"a\":1,\"b\":2}\n{\"a\":3,\"b\":4}\n{\"a\":5}\n");
            string[] before = Left();
            void Refused(string what, int code, string says, params string[] line)
            {
                Counting(measure: false, codec =>
                {
                    var run = TrainCli(["predict", .. line, "-d", d]);
                    Check(run.Code == code && run.Err.Contains(says, StringComparison.Ordinal) && codec.Read == 0, $"{what}: exit {run.Code}, {codec.Read} pages read: {run.Err}");
                    return 0;
                });
                Check(Left().SequenceEqual(before), $"{what}: left behind: {string.Join(", ", Left().Except(before))}");
            }

            string Out(string name) => Path.Combine(folder, name);
            foreach (string rows in new[] { "classes", "boxes", "package" })
            {
                Refused($"{rows}, an ending nothing writes", 2, "unknown output format", [.. models[rows], pages, "-o", Out("out.txt")]);
                Refused($"{rows}, a folder", 2, "unknown output format", [.. models[rows], pages, "-o", empty]);
                Refused($"{rows}, a place under a file", 2, "it cannot be written", [.. models[rows], pages, "-o", Path.Combine(file, "new", "out.csv")]);
            }

            foreach (string saved in new[] { "masks", "features" })
            {
                Refused($"{saved}, a file", 2, "that is a file; give a folder", [.. models[saved], pages, "-o", file]);
            }

            Refused("a decoder for a classifier", 2, "--decoder is for detectors", [.. models["classes"], pages, "--decoder", "beam"]);
            Refused("a number that is none", 2, "--top, --max and --batch need positive numbers", [.. models["classes"], pages, "--batch", "0"]);
            Refused("a share past 1", 2, "--iou needs a number from 0 to 1", [.. models["boxes"], pages, "--iou", "1.5"]);
            Refused("no pages", 2, "No images in", [.. models["classes"], empty]);
            Refused("a page that is not there", 2, "Image not found", [.. models["classes"], pages, Out("nowhere.png")]);
            Refused("a page no codec reads, the fifth", 1, "not an image format of the registered codecs", [.. models["classes"], broken, "-o", Out("out.csv")]);
            Refused("weights that are not there", 2, "no such file", [.. models["classes"], pages, "--weights", Out("none.ikw")]);
            Refused("a row without all its numbers, the third", 1, "Row 3 of", package, "-i", table, "-o", Out("out.csv"));

            // A document, its limits told from its pages' sizes.
            string report = DocumentFile(folder, "report.pdf", DocumentBytes(b =>
            {
                for (int i = 0; i < 4; i++)
                {
                    DocumentScan(b.AddPage(60, 80));
                }
            }));
            before = Left();
            Refused("a document of too many pages", 2, "max_pages", [.. models["classes"], pages, report, "--document-option", "max_pages=3", "-o", Out("out.csv")]);
            Refused("a document of too many pixels", 2, "max_total_pixels", [.. models["classes"], pages, report, "--document-option", "dpi=72", "--document-option", "max_total_pixels=15000", "-o", Out("out.csv")]);
            var fits = TrainCli(["predict", .. models["classes"], report, "--document-option", "dpi=72", "--document-option", "max_total_pixels=19200", "-d", d]);
            Check(fits.Code == 0, $"4 pages of 60 x 80 within 19,200 pixels: {fits.Err}");

            string[] Left() => [.. Directory.EnumerateFileSystemEntries(folder, "*", SearchOption.AllDirectories).Order(StringComparer.Ordinal)];
        }
        finally
        {
            ImageFamilyPlugin.Unregister();
            Directory.Delete(folder, true);
        }
    }

    private static void CliOutputsChecked(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;
        }

        string folder = TempFolder("cli-outputs");
        try
        {
            string file = Path.Combine(folder, "a-file"), under = Path.Combine(file, "made", "out.json");
            File.WriteAllText(file, "here before");

            // Every option of every command that names something to write, by the names such options have.
            string[] names = ["--out", "--report", "--proof", "--precompute"];
            var written = CommandTable.All.SelectMany(c => c.ValueOptions.Where(names.Contains).Select(o => (Command: c, Option: o))).ToList();
            Check(written.Count > 40, $"{written.Count} outputs of the tool's commands");
            foreach (var (command, option) in written)
            {
                string path = option == "--proof" ? Path.ChangeExtension(under, ".png") : under;
                var run = TrainCli([.. command.Name.Split(' '), option, path]);
                Check(run.Code == ExitCodes.Usage && run.Err.Contains($"{option} {path}", StringComparison.Ordinal) && run.Err.Contains("it cannot be written", StringComparison.Ordinal),
                    $"idrak {command.Name} {option} under a file: exit {run.Code}: {run.Err}");
            }

            // Endings known before the work, and a file's folder made for it, but not left behind by a run that is refused.
            string rows = Path.Combine(folder, "rows.jsonl"), deep = Path.Combine(folder, "new", "deeper", "out.jsonl");
            File.WriteAllText(rows, "{\"a\":1}\n{\"a\":2}\n{\"a\":2}\n");
            foreach (string[] line in new string[][] { ["data", "convert", rows, Path.Combine(folder, "x.docx")], ["data", "sample", rows, "-n", "1", "-o", Path.Combine(folder, "x.docx")], ["data", "dedupe", rows, "-o", Path.Combine(folder, "x.docx")] })
            {
                var run = TrainCli(line);
                Check(run.Code == ExitCodes.Usage && run.Err.Contains("unknown output format; use .jsonl, .json, .csv, .tsv", StringComparison.Ordinal), $"{string.Join(' ', line)}: exit {run.Code}: {run.Err}");
            }

            var refused = TrainCli("data", "sample", rows, "-n", "0", "-o", deep);
            Check(refused.Code != 0 && !Directory.Exists(Path.Combine(folder, "new")), $"a refused run leaves no folder: {refused.Err}");
            Check(TrainCli("data", "sample", rows, "-n", "2", "-o", deep).Code == 0 && File.ReadAllLines(deep).Length == 2, "a run that works has its folder");
            Check(Directory.EnumerateFileSystemEntries(folder).Count() == 3 && File.ReadAllText(file) == "here before", $"left: {string.Join(", ", Directory.EnumerateFileSystemEntries(folder))}");

            // A file another program holds cannot be written over; one that can be is not touched by the check.
            using (new FileStream(rows, FileMode.Open, FileAccess.Read, OperatingSystem.IsWindows() ? FileShare.None : FileShare.ReadWrite))
            {
                bool held = false;
                try
                {
                    CommandOutputs.Check(new CommandOutput("--out", rows));
                }
                catch (UsageException)
                {
                    held = true;
                }

                Check(held == OperatingSystem.IsWindows(), "a file that is held");
            }

            CommandOutputs.Check(new CommandOutput("--out", rows));
            Check(File.ReadAllLines(rows).Length == 3, "the check writes nothing");
        }
        finally
        {
            Directory.Delete(folder, true);
        }
    }

    private static void CliRowWriter(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;
        }

        string folder = TempFolder("cli-row-writer");
        try
        {
            JsonObject[] rows =
            [
                new() { ["file"] = "a, \"b\".png", ["text"] = "one\ntwo\tthree", ["n"] = 1.5 },
                new() { ["file"] = "\u0633\u0637\u0631", ["text"] = null, ["n"] = 2, ["list"] = new JsonArray(1, new JsonObject { ["x"] = "y" }) },
                new() { ["n"] = 3 },
            ];
            foreach (string ending in new[] { "jsonl", "json", "csv", "tsv" })
            {
                foreach (int count in new[] { 0, 1, 3 })
                {
                    string once = Path.Combine(folder, $"once-{count}.{ending}"), each = Path.Combine(folder, $"each-{count}.{ending}");
                    Check(RowFiles.Write(rows.Take(count), once) == count, $"{ending}: {count} rows");
                    using (var writer = new RowFiles.RowWriter(each, RowFiles.Columns(rows.Take(count).Select(r => r.Select(p => p.Key)))))
                    {
                        Check(!File.Exists(each), $"{ending}: no file before the first row");
                        for (int i = 0; i < count; i++)
                        {
                            writer.Write(rows[i]);
                            writer.Flush();
                            string so = Shared(each);
                            Check(ending switch
                            {
                                "json" => JsonNode.Parse(so)!.AsArray().Count == i + 1,
                                "jsonl" => so.EndsWith('\n') && so.Count(c => c == '\n') == i + 1,
                                _ => so.EndsWith('\n'),
                            }, $"{ending}: whole after {i + 1}: {so}");
                        }

                        Check(writer.Finish() == count, $"{ending}: {count} rows, one by one");
                    }

                    Check(File.ReadAllBytes(once).AsSpan().SequenceEqual(File.ReadAllBytes(each)), $"{ending}, {count} rows: once {File.ReadAllText(once)} each {File.ReadAllText(each)}");
                }

                string all = File.ReadAllText(Path.Combine(folder, $"once-3.{ending}")), expected = ending switch
                {
                    "json" => new JsonArray([.. rows.Select(r => r.DeepClone())]).ToJsonString(CommandContext.JsonOutput) + "\n",
                    "jsonl" => string.Concat(rows.Select(r => r.ToJsonString(CommandContext.JsonLine) + "\n")),
                    "csv" => "file,text,n,list\n\"a, \"\"b\"\".png\",\"one\ntwo\tthree\",1.5,\n\u0633\u0637\u0631,,2,\"[1,{\"\"x\"\":\"\"y\"\"}]\"\n,,3,\n".ReplaceLineEndings("\n"),
                    _ => null!,
                };
                Check(expected is null || (ending == "csv" ? all.ReplaceLineEndings("\n") : all) == expected, $"{ending}: {all}");
            }

            static string Shared(string path)
            {
                using var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);   // another program reads it while it is written
                using var reader = new StreamReader(file, new UTF8Encoding(false));
                return reader.ReadToEnd();
            }
        }
        finally
        {
            Directory.Delete(folder, true);
        }
    }

    private static void CliPictureBatches(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;
        }

        var random = new Random(5);
        foreach (int sizes in new[] { 1, 4 })
        {
            InBatches([.. Enumerable.Range(0, 200).Select(_ => 10 * (1 + random.Next(sizes)))], sizes == 1);
        }
    }

    private static void InBatches(int[] widths, bool alike)
    {
        int asked = 0;
        IEnumerable<PictureItem> Given()
        {
            for (int i = 0; i < widths.Length; i++)
            {
                asked++;
                yield return new PictureItem(i, $"{i}", $"{i}", widths[i], 5, 100, () => throw new InvalidOperationException("not read here"));
            }
        }

        const int Most = 7;
        var batches = new List<int[]>();
        var done = new bool[widths.Length];
        new PictureBatches(Given(), p => (p.Height, p.Width), new MeasuredBatches(Device.Cpu, Most)).Run(batch =>
        {
            int front = Array.IndexOf(done, false);
            Check(batch[0].Index == front, $"the batch begins with {batch[0].Index}, {front} has waited longest");
            Check(batch.Count <= Most && batch.All(p => p.Width == batch[0].Width), "one size");
            Check(!alike || asked == batch[^1].Index + 1, $"pages of one size: {asked} asked for, the batch ends with {batch[^1].Index}");
            foreach (var picture in batch)
            {
                done[picture.Index] = true;
            }

            batches.Add([.. batch.Select(p => p.Index)]);
        });
        Check(done.All(x => x), "every page");

        // Each size's pages in the same batches as if its pages were alone.
        foreach (var size in Enumerable.Range(0, widths.Length).GroupBy(i => widths[i]))
        {
            var own = batches.Where(b => widths[b[0]] == size.Key).ToList();
            Check(own.Select(b => string.Join(",", b)).SequenceEqual(size.Chunk(Most).Select(b => string.Join(",", b))), $"size {size.Key}: {string.Join(" | ", own.Select(b => string.Join(",", b)))}");
        }
    }

    private static void VisionOneByOne(Device device)
    {
        var random = new Random(8);
        ImageData Image(int width, int height)
        {
            var pixels = new float[3 * width * height];
            for (int i = 0; i < pixels.Length; i++)
            {
                pixels[i] = random.NextSingle();
            }

            return new ImageData(pixels, 3, height, width);
        }

        ImageData[] images = [Image(30, 20), Image(30, 20), Image(16, 16), Image(41, 23), Image(16, 16)];
        using var network = Network.Image(3, 16, 16).OnDevice(device).Seed(5).Conv2d(4, 3, padding: 1).ReLU().Conv2d(3, 1).Build();
        network.Eval();
        var resize = ImageModelFiles.Resize(3, 16, 16);
        foreach (var segmenter in new[] { new ModelSegmenter(network, 3, 16, 16, device), new ModelSegmenter(network, resize, device) })
        {
            var together = segmenter.Segment(images);
            int given = 0;
            var each = segmenter.SegmentEach(images.Select(i =>
            {
                given++;
                return i;
            })).ToList();
            Check(given == images.Length && together.Count == images.Length && each.Zip(together).All(p => p.First.Width == p.Second.Width && p.First.Labels.SequenceEqual(p.Second.Labels)), "the same masks");
            Check(together.Zip(images).All(p => p.First.Width == p.Second.Width && p.First.Height == p.Second.Height), "each at its image's size");
            Check(segmenter.Segment([]).Count == 0, "none for none");
        }

        // Only the sizes of the images before it are kept when the next is asked for.
        var seen = new List<WeakReference>();
        int alive = 0;
        IEnumerable<ImageData> Made()
        {
            for (int n = 0; n < 6; n++)
            {
                GC.Collect();
                GC.WaitForPendingFinalizers();
                GC.Collect();
                alive = Math.Max(alive, seen.Count(w => w.IsAlive));
                yield return New();
            }

            ImageData New()
            {
                var image = Image(64, 64);
                seen.Add(new WeakReference(image));
                return image;
            }
        }

        _ = new ModelSegmenter(network, resize, device).SegmentEach(Made()).Count();
        Check(alive <= 1, $"{alive} images alive when the next is asked for");
    }
}
