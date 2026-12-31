// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;
using Idrak;
using Idrak.Cli.Commands.Run;
using Idrak.Cli.Shared;
using Idrak.Inference;
using Idrak.Layers;
using Idrak.Onnx;
using Idrak.PluginTests;
using Idrak.Text.Generation;
using Idrak.Vision.Abstractions;

// Documents on the command line: run --document, --input, --image with a PDF; chat --document and /document; predict on a
// document's pages; the refusals (missing, damaged, encrypted, pages it does not have, a text model and a scan, more
// pages than the context window holds). With the tiny models and documents made here.
internal abstract partial class DesktopTests
{
    internal static readonly (string Name, Action<Device> Run)[] CliDocumentInputGroup =
    [
        ("cli documents: run --document gives a text model the pages' text (--pages, --document-option heading) as the same text typed gives; what was given goes to the error output, to \"documents\" with -j; --input with a document gives its text; an encoder-decoder's source", CliDocumentRun),
        ("cli documents: run --image and --document with the tiny Gemma 3: a scanned page is the answer its picture gives, a text page its text; a document after an image keeps the order", CliDocumentRunVision),
        ("cli documents: refused before the model is loaded: missing, damaged, encrypted (naming --password), pages it does not have, a wrong option; after: a scan for a text model, more pages than fit (saying which do), given with over_limit=leave-out", CliDocumentRefusals),
        ("cli documents: chat --document, --file and /document FILE PAGES: read with the next message, kept in the history as its pages; a document that does not fit leaves the message unsent; /image with a document needs a model that reads images", CliDocumentChat),
        ("cli documents: predict on a PDF classifies its pages drawn as the same pages drawn to files; --pages; a pattern; the drawn files removed", CliDocumentPredict),
        ("cli documents: predict names a document's page by the document and its number, never the file it was drawn to: classes, boxes, masks, features, lines and a package, in -j, -o and the tables; masks and features saved under the page's name", CliDocumentPredictNames),
        ("cli documents: predict's rows of ordinary images are the same alone and beside documents: the path as given, the same columns and values, in -j, -o and the tables", CliDocumentPredictImages),
    ];

    private static string DocumentFile(string folder, string name, byte[] bytes)
    {
        string path = Path.Combine(folder, name);
        File.WriteAllBytes(path, bytes);
        return path;
    }

    private static void CliDocumentRun(Device device)
    {
        string folder = TempFolder("cli-documents");
        try
        {
            string report = DocumentFile(folder, "report.pdf", ReportDocument());
            string[] greedy = ["--max-tokens", "5", "--temperature", "0", "-j"];

            // The same prompt typed: the same answer, the same tokens.
            string pageText;
            using (var input = DocumentInput.Open(report))
            {
                pageText = input.Read().ElementAt(1).Text!;
            }

            var (code, text, error) = RunIdrakOn(device, null, ["run", CliModel, "What does it say?", "--document", report, "--pages", "2", "--document-option", "heading=none", .. greedy]);
            Check(code == 0, $"run --document: {code} {error}");
            var json = JsonOf(text, "run --document");
            var (_, typed, _) = RunIdrakOn(device, null, ["run", CliModel, $"{pageText}\n\nWhat does it say?", .. greedy]);
            Check((string?)json["text"] == (string?)JsonOf(typed, "typed")["text"] && (int)json["prompt_tokens"]! == (int)JsonOf(typed, "typed")["prompt_tokens"]!, $"a page is what its text typed is: {text} {typed}");
            Check((string?)json["documents"]![0]!["text_pages"] == "2" && (int)json["documents"]![0]!["tokens"]! > 0 && OnlyLoadReport(error), $"with -j what was given is in the document: {text} {error}");

            // Without -j it goes to the error output, never into the answer.
            (code, text, error) = RunIdrakOn(device, null, "run", CliModel, "What does it say?", "--document", report, "--max-tokens", "3", "--temperature", "0");
            Check(code == 0 && error.Contains("report.pdf (3 pages): pages 1-3 as text", StringComparison.Ordinal) && !text.Contains("report.pdf", StringComparison.Ordinal), $"the report on the error output: {error}");

            // --input with a document: its text layer after the prompt, as a text file's.
            string note = Path.Combine(folder, "note.txt");
            File.WriteAllText(note, pageText);
            var (_, fromText, _) = RunIdrakOn(device, null, ["run", CliModel, "Summarize", "-i", note, .. greedy]);
            var (inputCode, fromDocument, inputError) = RunIdrakOn(device, null, ["run", CliModel, "Summarize", "-i", report, "--pages", "2", .. greedy]);
            Check(inputCode == 0 && (int)JsonOf(fromText, "text file")["prompt_tokens"]! == (int)JsonOf(fromDocument, "--input document")["prompt_tokens"]!
                  && (string?)JsonOf(fromText, "text file")["text"] == (string?)JsonOf(fromDocument, "--input document")["text"], $"--input with a document: {fromDocument} {fromText} {inputError}");

            // An encoder-decoder reads its source text alone: a document's text follows the prompt.
            string t5 = T5Folder("tiny-t5-gated");
            var (sourceCode, fromSource, sourceError) = RunIdrakOn(device, null, ["run", t5, "Summarize", "--document", report, "--pages", "2", .. greedy]);
            var (_, fromPrompt, _) = RunIdrakOn(device, null, ["run", t5, $"Summarize\n\n{pageText}", .. greedy]);
            Check(sourceCode == 0 && (string?)JsonOf(fromSource, "an encoder-decoder")["text"] == (string?)JsonOf(fromPrompt, "an encoder-decoder, typed")["text"], $"an encoder-decoder's source: {fromSource} {fromPrompt} {sourceError}");

            string help = RunIdrakOn(device, null, "run", "--help").Output;
            Check(new[] { "--document FILE", "--pages RANGE", "--document-as MODE", "--password PW", "--document-option K=V", "IDRAK_DOCUMENT_INPUT" }.All(o => help.Contains(o, StringComparison.Ordinal)), "run's help names the document options");
        }
        finally
        {
            Directory.Delete(folder, true);
        }
    }

    private static void CliDocumentRunVision(Device device)
    {
        RegisterGemma3Vision();
        string folder = TempFolder("cli-documents-vision");
        try
        {
            string scan = DocumentFile(folder, "scan.pdf", DocumentBytes(b => DocumentScan(b.AddPage(300, 400))));
            string mixed = DocumentFile(folder, "mixed.pdf", DocumentBytes(b =>
            {
                DocumentText(b.AddPage(300, 400), "A short page.", 30, 60);
                DocumentScan(b.AddPage(300, 400));
            }));
            string drawn = Path.Combine(folder, "scan.png");
            using (var input = DocumentInput.Open(scan, new DocumentInputOptions { Draw = new DocumentDrawOptions { Dpi = 72 } }))
            {
                File.WriteAllBytes(drawn, input.Read().Single().Image!.Data.ToArray());
            }

            string[] greedy = ["What is in this image?", "--temperature", "0", "--max-tokens", "8", "-j"];
            string[] small = ["--document-option", "dpi=72"];
            JsonObject Run(string what, params string[] args)
            {
                var (code, text, error) = RunIdrakOn(device, null, ["run", VlmModel, .. args, .. greedy]);
                Check(code == 0, $"{what}: {code} {error}");
                return JsonOf(text, what);
            }

            var picture = Run("--image a PNG", "--image", drawn);
            foreach (string option in new[] { "--image", "--document" })
            {
                var page = Run($"{option} a scanned PDF", [option, scan, .. small]);
                Check((string?)page["text"] == (string?)picture["text"] && (int)page["prompt_tokens"]! == (int)picture["prompt_tokens"]! && (string?)page["documents"]![0]!["image_pages"] == "1", $"{option} a scanned page is its picture: {page}, {picture}");
            }

            // Two pages: text, then a picture; after an image given first, and grey pictures read as grey images are.
            var both = Run("--document text and scan", ["--document", mixed, "--document-option", "heading=none", .. small]);
            Check((string?)both["documents"]![0]!["text_pages"] == "1" && (string?)both["documents"]![0]!["image_pages"] == "2" && (int)both["prompt_tokens"]! > (int)picture["prompt_tokens"]!, $"{both}");
            var order = Run("--image twice", ["--image", drawn, "--image", scan, .. small]);
            var twice = Run("--image the PNG twice", "--image", drawn, "--image", drawn);
            Check((string?)order["text"] == (string?)twice["text"] && order["images"]!.AsArray().Count == 2, $"an image, then a document: {order}, {twice}");
            var grey = Run("--grayscale", ["--document", scan, "--grayscale", .. small]);
            Check((string?)grey["text"] == (string?)Run("--grayscale a PNG", "--image", drawn, "--grayscale")["text"], $"--grayscale: {grey}");
        }
        finally
        {
            Directory.Delete(folder, true);
        }
    }

    private static void CliDocumentRefusals(Device device)
    {
        string folder = TempFolder("cli-documents-refused");
        try
        {
            string report = DocumentFile(folder, "report.pdf", ReportDocument(12)), missing = Path.Combine(folder, "nosuch.pdf");
            string cut = DocumentFile(folder, "cut.pdf", ReportDocument()[..60]), scan = DocumentFile(folder, "scan.pdf", DocumentBytes(b => DocumentScan(b.AddPage(300, 400))));
            string locked = DocumentFile(folder, "locked.pdf", DocumentBytes(b => DocumentText(b.AddPage(300, 400), "This is page 1 of the report.", 30, 60), new DocumentEncryption { UserPassword = "open", OwnerPassword = "owner" }));
            string notes = Path.Combine(folder, "notes.txt");
            File.WriteAllText(notes, "only words");
            void Refused(string says, string what, params string[] args)
            {
                var (code, text, error) = RunIdrakOn(device, null, ["run", CliModel, "What does it say?", "--max-tokens", "3", .. args]);
                Check(code == 2 && error.Contains(says, StringComparison.Ordinal), $"{what}: {code} '{error}' does not say '{says}' {text}");
            }

            Refused("Document file not found", "a missing document", "--document", missing);
            Refused("cut.pdf", "a damaged document", "--document", cut);
            Refused("notes.txt", "a text file as a document", "--document", notes);
            Refused("with --password", "an encrypted document", "--document", locked);
            Refused("locked.pdf", "a wrong password", "--document", locked, "--password", "wrong");
            Refused("The document has 12 pages: there is no page 40", "pages it does not have", "--document", report, "--pages", "2,40");
            Refused("does not name pages", "pages that are none", "--document", report, "--pages", "first");
            Refused("No document setting 'nosuch'; they are as, pages", "an unknown setting", "--document", report, "--document-option", "nosuch=1");
            Refused("needs KEY=VALUE", "a setting without a value", "--document", report, "--document-option", "dpi");
            Refused("registered", "an unknown mode", "--document", report, "--document-as", "ocr");
            Refused("the model reads no pictures", "a scan for a text model", "--document", scan);
            Refused("--image", "a document's pictures for a text model", "--image", scan);

            // More pages than the window holds: which fit is said, and they do.
            Refused("of the 12 pages asked for, page", "more than the context window holds", "--document", report);
            Refused("over_limit=leave-out", "the option that changes it is named", "--document", report);
            Refused("at most 4 are given (max_pages)", "past a limit of one's own", "--document", report, "--document-option", "max_pages=4");
            var (code, text, error) = RunIdrakOn(device, null, "run", CliModel, "What does it say?", "--max-tokens", "3", "--document", report, "--document-option", "over_limit=leave-out", "-j");
            Check(code == 0 && JsonOf(text, "leave-out")["documents"]![0]! is { } given && given["left_out"] is not null && given["text_pages"] is not null, $"what fits is given: {text} {error}");
            (code, _, error) = RunIdrakOn(device, null, "run", CliModel, "What does it say?", "--max-tokens", "3", "--document", locked, "--password", "open");
            Check(code == 0 && error.Contains("page 1 as text", StringComparison.Ordinal), $"the right password: {error}");
        }
        finally
        {
            Directory.Delete(folder, true);
        }
    }

    private static void CliDocumentChat(Device device)
    {
        string folder = TempFolder("cli-documents-chat");
        try
        {
            string report = DocumentFile(folder, "report.pdf", ReportDocument()), book = DocumentFile(folder, "book.pdf", ReportDocument(20)), history = Path.Combine(folder, "history.json");
            string[] plain = ["--max-tokens", "2", "--temperature", "0", "--document-option", "heading=none"];
            string input = string.Join('\n', $"/document {report} 2", "What does it say?", "/document", "/document nosuch.pdf", $"/document {report} 9", $"/document {book}", "never sent", $"/image {report}", "/exit");
            var (code, text, error) = RunIdrakOn(device, input, ["chat", CliModel, "--history", history, .. plain]);
            Check(code == 0 && text.Contains("report.pdf will be sent with the next message (its pages: 1 of 3).", StringComparison.Ordinal), $"/document: {code} {text} {error}");
            Check(text.Contains("/document needs a file name", StringComparison.Ordinal) && text.Contains("No file nosuch.pdf.", StringComparison.Ordinal) && text.Contains("there is no page 9", StringComparison.Ordinal), $"what is wrong is said: {text}");
            Check(text.Contains("The message was not sent and its documents were taken off", StringComparison.Ordinal) && error.Contains("of the 20 pages asked for", StringComparison.Ordinal), $"a document that does not fit: {text} {error}");
            Check(error.Contains("report.pdf (3 pages): page 2 as text", StringComparison.Ordinal), $"what was given: {error}");
            var messages = ChatHistory.Load(history);
            Check(messages.Count == 2 && messages[0].Content.StartsWith("This is page 2 of the report.", StringComparison.Ordinal) && messages[0].Content.EndsWith("What does it say?", StringComparison.Ordinal) && !messages[0].Parts.Any(p => p is ChatDocument),
                $"the history keeps the page, not the file: {messages[0].Content}");

            // With the first message, from the command line: --document and --file alike; the next message has it before it.
            foreach (string option in new[] { "--document", "--file" })
            {
                File.Delete(history);
                (code, text, error) = RunIdrakOn(device, "first\nsecond\n/exit", ["chat", CliModel, "--history", history, option, report, "--pages", "1", .. plain]);
                messages = ChatHistory.Load(history);
                Check(code == 0 && messages.Count == 4 && messages[0].Content.Contains("This is page 1 of the report.", StringComparison.Ordinal) && messages[2].Content == "second", $"chat {option}: {code} {error}");
            }
        }
        finally
        {
            Directory.Delete(folder, true);
        }
    }

    private static void CliDocumentPredict(Device device)
    {
        string d = device.ToString(), plugin = ImagePluginPath, resnet = TestData("image-families/tiny-resnet"), folder = TempFolder("cli-documents-predict");
        ImageFamilyPlugin.Unregister();
        try
        {
            string document = DocumentFile(folder, "pages.pdf", DocumentBytes(b =>
            {
                DocumentScan(b.AddPage(300, 400));
                DocumentText(b.AddPage(300, 400), "The report closed.", 30, 60, 24);
                DocumentScan(b.AddPage(400, 300));
            }));
            var files = new List<string>();
            using (var input = DocumentInput.Open(document, new DocumentInputOptions { Mode = DocumentInputModes.Images, Draw = new DocumentDrawOptions { Dpi = 72 } }))
            {
                foreach (var page in input.Read())
                {
                    files.Add(DocumentFile(folder, $"page-{page.Number}.png", page.Image!.Data.ToArray()));
                }
            }

            int TempPages() => Directory.GetDirectories(Path.GetTempPath(), "idrak-pages-*").Length;
            int before = TempPages();
            string Values(JsonObject json) => string.Join("; ", json["predictions"]!.AsArray().Select(p => $"{(string?)p!["class"]} {(double)p["probability"]!:F6}"));
            var expected = TrainCliJson(["predict", "-P", plugin, resnet, .. files, "-d", d]);
            var drawn = TrainCliJson("predict", "-P", plugin, resnet, document, "--document-option", "dpi=72", "-d", d);
            Check((int)drawn["images"]! == 3 && Values(drawn) == Values(expected), $"a document's pages: {drawn}, the pages drawn: {expected}");
            Check(drawn["predictions"]!.AsArray().Select(p => (string)p!["file"]!).SequenceEqual([$"{document}, page 1", $"{document}, page 2", $"{document}, page 3"]), $"each named by its page: {drawn}");
            var some = TrainCliJson("predict", "-P", plugin, resnet, Path.Combine(folder, "*.pdf"), files[0], "--pages", "3", "--document-option", "dpi=72", "-d", d);
            Check((int)some["images"]! == 2 && some["predictions"]!.AsArray().Select(p => (string)p!["file"]!).SequenceEqual([$"{document}, page 3", files[0]]), $"a pattern, a page and an image: {some}");
            Check(TempPages() <= before, "the pages drawn to files are removed");
            var wrong = TrainCli("predict", "-P", plugin, resnet, document, "--pages", "7", "-d", d);
            Check(wrong.Code == 2 && wrong.Err.Contains("there is no page 7", StringComparison.Ordinal), $"pages it does not have: {wrong.Code} {wrong.Err}");
        }
        finally
        {
            Directory.Delete(folder, true);
        }
    }

    // Every kind of image model predict writes rows for, each with its options and what it saves: tiny ones, made or read here.
    private static (string What, string[] Model, string[] Options, string? Saves)[] PredictModels(string folder)
    {
        string families = TestData("image-families"), plugin = ImagePluginPath;
        string Exported(string name, string family, NetworkBuilder network)
        {
            string model = Directory.CreateDirectory(Path.Combine(folder, name)).FullName;
            using (var built = network.Build())
            {
                built.ExportOnnx(Path.Combine(model, "model.onnx"), 3, 16, 16);
            }

            File.WriteAllText(Path.Combine(model, "config.json"), new JsonObject
            {
                ["architectures"] = new JsonArray(family), ["image_size"] = new JsonArray(16, 16), ["id2label"] = new JsonObject { ["0"] = "background", ["1"] = "ink", ["2"] = "edge" },
            }.ToJsonString());
            return model;
        }

        return
        [
            ("classes", ["-P", plugin, Path.Combine(families, "tiny-resnet")], ["--top", "2"], null),
            ("boxes", ["-P", plugin, Path.Combine(families, "tiny-detector")], ["--threshold", "0", "--max", "2"], null),
            ("masks", ["-P", plugin, Exported("segmenter", ImageFamilyPlugin.Segmenter, Network.Image(3, 16, 16).OnDevice(Device.Cpu).Seed(5).Conv2d(4, 3, padding: 1).ReLU().Conv2d(3, 1))], [], ".png"),
            ("features", ["-P", plugin, Exported("backbone", ImageFamilyPlugin.Backbone, Network.Image(3, 16, 16).OnDevice(Device.Cpu).Seed(6).Conv2d(4, 3, stride: 2, padding: 1).ReLU())], [], ".npy"),
            ("lines", [LineCheckpoint(Path.Combine(folder, "lines"))], [], null),
        ];
    }

    private static string[] FilesOf(JsonObject json) => [.. json["predictions"]!.AsArray().Select(p => (string)p!["file"]!)];

    // Two documents of one name in two folders, twelve small pages each, two of them asked for.
    private static (string First, string Second) TwoReports(string folder)
    {
        byte[] bytes = DocumentBytes(b =>
        {
            for (int i = 0; i < 12; i++)
            {
                DocumentScan(b.AddPage(60, 80));
            }
        });
        return (DocumentFile(Directory.CreateDirectory(Path.Combine(folder, "scans")).FullName, "report.pdf", bytes),
            DocumentFile(Directory.CreateDirectory(Path.Combine(folder, "letters")).FullName, "report.pdf", bytes));
    }

    private static void CliDocumentPredictNames(Device device)
    {
        string d = device.ToString(), folder = TempFolder("cli-documents-predict-names");
        ImageFamilyPlugin.Unregister();
        ImageModelFamilies.Register(new TestLineFamily());
        try
        {
            var (first, second) = TwoReports(folder);
            string[] pages = [first, second, "--pages", "2,11"], names = [$"{first}, page 2", $"{first}, page 11", $"{second}, page 2", $"{second}, page 11"];
            string[] shown = ["report.pdf, page 2", "report.pdf, page 11", "report.pdf, page 2", "report.pdf, page 11"];
            void Untraced(string what, params string[] texts) => Check(!texts.Any(t => t.Contains("idrak-pages-", StringComparison.Ordinal)), $"{what}: the temporary folder is named: {string.Join("\n", texts)}");
            void Shows(string what, string table)
            {
                // A row's first cell, quoted for its comma; a detector writes a row a box.
                var cells = table.ReplaceLineEndings("\n").Split('\n').Where(l => l.StartsWith("\"report.pdf", StringComparison.Ordinal)).Select(l => l[1..l.IndexOf('"', 1)]).ToList();
                Check(cells.Where((c, i) => i == 0 || c != cells[i - 1]).SequenceEqual(shown), $"{what}, its table: {table}");
            }

            foreach (var (what, model, options, saves) in PredictModels(folder))
            {
                string saved = Path.Combine(folder, what + (saves is null ? ".csv" : ""));
                var json = TrainCliJson(["predict", .. model, .. pages, .. options, "-d", d]);
                Check(FilesOf(json).SequenceEqual(names), $"{what}, -j: {json}");
                var table = TrainCli(["predict", .. model, .. pages, .. options, "-o", saved, "--format", "csv", "-d", d]);
                Check(table.Code == 0, $"{what}: {table.Code} {table.Err}");
                Shows(what, table.Out);
                Untraced(what, json.ToJsonString(), table.Out, table.Err);
                if (saves is null)
                {
                    string rows = File.ReadAllText(saved);
                    Untraced($"{what}, -o", rows);
                    int at = 0;
                    Check(names.All(n => (at = rows.IndexOf($"\n\"{n}\",", at, StringComparison.Ordinal)) >= 0), $"{what}, -o names each page in order: {rows}");
                }
                else
                {
                    string[] wanted = [.. new[] { "report.pdf.page-02", "report.pdf.page-11", "report.pdf.page-02-2", "report.pdf.page-11-2" }.Select(n => n + saves)];
                    Check(Directory.GetFiles(saved).Select(f => Path.GetFileName(f)).Order(StringComparer.Ordinal).SequenceEqual(wanted.Order(StringComparer.Ordinal)), $"{what} saved: {string.Join(", ", Directory.GetFiles(saved))}");
                }
            }

            // A model package's own rows.
            string package = Path.Combine(folder, "halves.ikm");
            using (var network = Network.Image(1, 8, 8).OnDevice(device).Seed(3).Flatten().Linear(2).Build())
            using (var predictor = Predictor.For(network).InputShape(1, 8, 8).Softmax().Classes(["left", "right"]).Build())
            {
                predictor.Save(package);
            }

            var packaged = TrainCliJson("predict", package, first, "--pages", "2,11", "-d", d);
            var printed = TrainCli("predict", package, first, "--pages", "2,11", "-d", d);
            string written = Path.Combine(folder, "halves.jsonl");
            Check(TrainCli("predict", package, first, "--pages", "2,11", "-o", written, "-d", d).Code == 0 && FilesOf(packaged).SequenceEqual(names[..2])
                  && File.ReadAllLines(written).Select(l => (string)JsonNode.Parse(l)!["file"]!).SequenceEqual(names[..2]), $"a package: {packaged}");
            Check(printed.Code == 0 && printed.Out.Contains("report.pdf, page 2 ", StringComparison.Ordinal) && printed.Out.Contains("report.pdf, page 11 ", StringComparison.Ordinal), $"a package's table: {printed.Out}");
            Untraced("a package", packaged.ToJsonString(), printed.Out, printed.Err, File.ReadAllText(written));
        }
        finally
        {
            ImageModelFamilies.Unregister(LineFamily);
            ImageFamilyPlugin.Unregister();
            Directory.Delete(folder, true);
        }
    }

    private static void CliDocumentPredictImages(Device device)
    {
        string d = device.ToString(), folder = TempFolder("cli-documents-predict-images");
        ImageFamilyPlugin.Unregister();
        ImageModelFamilies.Register(new TestLineFamily());
        try
        {
            var (report, _) = TwoReports(folder);
            string[] images = FamilyImages[..2], shown = ["a.png", "b.png"];
            static string[] Lines(string text) => text.ReplaceLineEndings("\n").Split('\n', StringSplitOptions.RemoveEmptyEntries);
            foreach (var (what, model, options, saves) in PredictModels(folder))
            {
                string saved = Path.Combine(folder, what + (saves is null ? ".csv" : ""));
                string[] run = ["predict", .. model, .. options, "--batch", "1", "-d", d];                     // one image at once, so what is beside it changes no bit
                string[] output = saves is null ? [] : ["-o", saved];
                var alone = TrainCliJson([.. run, .. images, .. output]);
                var beside = TrainCliJson([.. run, images[0], report, images[1], "--pages", "3", .. output]);
                Check(FilesOf(alone).SequenceEqual(images) && FilesOf(beside).SequenceEqual([images[0], $"{report}, page 3", images[1]]), $"{what}: an image is its path as given: {alone} {beside}");
                Check(JsonNode.DeepEquals(alone["predictions"]![0], beside["predictions"]![0]) && JsonNode.DeepEquals(alone["predictions"]![1], beside["predictions"]![2]), $"{what}: the images' rows: {alone} {beside}");

                var table = Lines(TrainCli([.. run, .. images, "-o", saved, "--format", "csv"]).Out);
                string[] rows = saves is null ? File.ReadAllLines(saved) : [];
                var mixed = Lines(TrainCli([.. run, images[0], report, images[1], "--pages", "3", "-o", saved, "--format", "csv"]).Out);
                bool Page(string line) => line.Contains("report.pdf, page 3", StringComparison.Ordinal);
                bool Image(string line) => shown.Any(n => line.StartsWith(n + ",", StringComparison.Ordinal));
                Check(table.Any(Image) && mixed.Any(Page) && table.Where(Image).SequenceEqual(mixed.Where(Image)), $"{what}: the table's rows: {string.Join("\n", table)}\n{string.Join("\n", mixed)}");
                if (saves is null)
                {
                    string[] all = File.ReadAllLines(saved);
                    Check(rows.Length > 2 && rows[1].StartsWith(images[0] + ",", StringComparison.Ordinal) && all.Any(Page) && all.Where(l => !Page(l)).SequenceEqual(rows), $"{what}: -o has the same columns and rows: {string.Join("\n", rows)}\n{string.Join("\n", all)}");
                }
            }
        }
        finally
        {
            ImageModelFamilies.Unregister(LineFamily);
            ImageFamilyPlugin.Unregister();
            Directory.Delete(folder, true);
        }
    }
}
