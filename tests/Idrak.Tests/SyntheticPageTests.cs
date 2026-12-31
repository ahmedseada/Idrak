// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.IO.Compression;
using System.Text;
using System.Text.Json.Nodes;
using Idrak.Abstraction.Data;
using Idrak.Abstraction.Generation;
using Idrak.Text;
using Idrak.Text.Abstractions;

// Tuning data from text: records' answers drawn as pages, scanned, written again with the page and the
// drawn text, read back by the tuning data formats.
internal abstract partial class DesktopTests : Tests
{
    private static readonly (string Name, Action<Device> Run)[] SyntheticDataGroup =
    [
        ("synthetic data: ShareGPT records with JSON answers become pages: each record written again in its shape with one page image, its answer's full text the drawn text, its other fields, fence and indentation kept, a manifest line a page; the tuning reader reads them with their images", SyntheticShareGpt),
        ("synthetic data: the same seed gives the same bytes on one worker or many, another seed other pages; images in a zip read back with the zip as the images root", SyntheticRepeatable),
        ("synthetic data: plain text documents and chat messages records are read, and written with one image each", SyntheticFormats),
        ("synthetic data: page parts fill their slots (digits, number, pick, field, date, hijri, line), drop a line whose field is missing, use the language's digits when drawn, keep a part out at chance 0; unknown keys and slots are refused", SyntheticParts),
        ("synthetic data: a record no font can draw, or with no text, is left out and said why; a font without a page's letters is not used for it; every record left out is an error", SyntheticSkips),
        ("synthetic data: the record formats and slots by name; an app's slot replaces the library's of its name only", SyntheticRegistries),
        ("synthetic data: page settings text sets the style's sizes and chances and the shapes layout's options (pen, binding and their keys), refusing unknown keys (naming every valid one) and values out of range; shape profiles are drawn per page and checked first; an indented answer keeps its own line ending (\\n or \\r\\n) on every machine", SyntheticStyle),
        ("synthetic data: idrak data synth (and synth) writes the pages with the fonts, parts, variants, scans, shapes and page settings given; a missing records file or font folder, or a bad setting or shape profile, is a usage error", SyntheticCli),
        ("synthetic data: handwriting habits are an option, off by default (the same bytes and labels); at chance 1 the label is the drawn text (label=drawn) or the source's (label=source) over the same image; habit.NAME, rules files, bad settings refused; the habits contract", SyntheticHabits),
    ];

    private static string SyntheticFolder(string name)
    {
        string folder = Path.Combine(Path.GetTempPath(), $"idrak-synthetic-{name}-{Guid.NewGuid():N}");
        Directory.CreateDirectory(folder);
        return folder;
    }

    private const string PartsJson = """
        {
          "headerStart": [["شركة النور للتقنية", "إدارة المشاريع"], ["{pick:الفرع الرئيسي|فرع الرياض}"]],
          "headerEnd": [["الرقم: {digits:5}", "التاريخ: {hijri} هـ"]],
          "subjects": ["الموضوع: {field:subject}"],
          "signatures": [["مدير الإدارة"]],
          "footers": ["هاتف {number:1000-9999}"],
          "chances": {"headerStart": 1, "headerEnd": 1, "subject": 1, "signature": 1, "footer": 1},
          "language": "ar"
        }
        """;

    private static SyntheticPageOptions SyntheticOptions(string folder, int variants = 2, int workers = 2, int seed = 7) => new()
    {
        Style = new PageStyle { Fonts = [SubsetFace(), FontFormats.Read(FontData("features.ttf")).Single()], Width = 620, Height = 877, BodySize = (14, 18) },
        Parts = SyntheticPageParts.FromJson(JsonNode.Parse(PartsJson)!.AsObject(), folder),
        Variants = variants, Workers = workers, Seed = seed, Scans = ["office", "none"],
    };

    private static string ShareGptInput(string folder)
    {
        string Record(int i, string answer) => SyntheticPages.Json(new JsonObject
        {
            ["conversations"] = new JsonArray(
                new JsonObject { ["from"] = "human", ["value"] = "<image>Extract details to JSON." },
                new JsonObject { ["from"] = "gpt", ["value"] = answer }),
            ["images"] = new JsonArray($"pages/{i}.png"),
            ["id"] = $"r{i}",
        });

        string fenced = "```json\n" + SyntheticPages.Json(new JsonObject { ["subject"] = "طلب نسخة", ["document_number"] = "4521", ["full_text_extract"] = "سعادة مدير المشروع المحترم\nنفيدكم بأن الفريق تقدم بطلب نسخة من التقرير رقم 4521." }) + "\n```";
        string indented = "{\n    \"full_text_extract\": \"تعميم رقم 77 لعام 1446\\nيعتمد ما يلي.\",\n    \"date\": \"1446/05/02\"\n}";
        string plain = "{\"full_text_extract\": \"The team met on 3 May 2025 and reviewed the plan.\", \"office\": \"General\", \"pages\": [1, 2]}";
        string path = Path.Combine(folder, "train.jsonl");
        File.WriteAllLines(path, [Record(0, fenced), Record(1, indented), Record(2, plain)], new UTF8Encoding(false));
        return path;
    }

    private static void SyntheticShareGpt(Device device)
    {
        string folder = SyntheticFolder("sharegpt");
        try
        {
            string input = ShareGptInput(folder);
            var reports = new List<SyntheticPagesProgress>();
            var result = SyntheticPages.Write(input, Path.Combine(folder, "out", "synthetic.jsonl"), SyntheticOptions(folder), new SyncProgress<SyntheticPagesProgress>(reports.Add));
            Check(result.Records == 3 && result.Pages == 6 && result.Skips.Count == 0, $"{result.Records} records, {result.Pages} pages, {result.Skips.Count} left out");
            Check(reports.Count > 0 && reports[^1].Pages == 6 && reports[^1].Total == 6, $"progress to {reports.LastOrDefault()?.Pages}/{reports.LastOrDefault()?.Total}");

            var lines = File.ReadAllLines(result.Data);
            var manifest = File.ReadAllLines(result.Manifest).Select(l => JsonNode.Parse(l)!).ToArray();
            Check(lines.Length == 6 && manifest.Length == 6, $"{lines.Length} records, {manifest.Length} manifest lines");
            for (int i = 0; i < lines.Length; i++)
            {
                var record = JsonNode.Parse(lines[i])!.AsObject();
                var turns = record["conversations"]!.AsArray();
                string image = (string)record["images"]![0]!;
                Check(record["images"]!.AsArray().Count == 1 && image == (string)manifest[i]["image"]! && File.Exists(Path.Combine(folder, "out", image)), $"record {i}: one image, {image}");
                Check((string)turns[0]!["value"]! == "<image>Extract details to JSON." && (string)record["id"]! == $"r{i / 2}", $"record {i}: its question and id kept");
                string answer = (string)turns[1]!["value"]!;
                string json = answer.StartsWith("```json\n", StringComparison.Ordinal) ? answer["```json\n".Length..^"\n```".Length] : answer;
                var fields = JsonNode.Parse(json)!.AsObject();
                string text = (string)fields["full_text_extract"]!;
                Check(text.Contains((i / 2) switch { 0 => "سعادة مدير المشروع المحترم", 1 => "تعميم رقم 77 لعام 1446", _ => "The team met on 3 May 2025" }, StringComparison.Ordinal),
                    $"record {i}: the body drawn and in the answer");
                Check(text.Contains("مدير الإدارة", StringComparison.Ordinal) && text.Contains("الرقم: ", StringComparison.Ordinal) && text.Contains("هاتف ", StringComparison.Ordinal),
                    $"record {i}: the header, signature and footer drawn and in the answer");
                switch (i / 2)
                {
                    case 0:
                        Check(answer.StartsWith("```json\n", StringComparison.Ordinal) && (string)fields["document_number"]! == "4521" && text.Contains("الموضوع: طلب نسخة", StringComparison.Ordinal),
                            "the fenced answer stays fenced, its fields kept, its subject drawn from its field");
                        break;
                    case 1:
                        Check(json.StartsWith("{\n    \"full_text_extract\": ", StringComparison.Ordinal) && json.EndsWith("\",\n    \"date\": \"1446/05/02\"\n}", StringComparison.Ordinal)
                              && !text.Contains("الموضوع", StringComparison.Ordinal), $"the answer indented by four spaces stays so; no subject field, no subject line: {json}");
                        break;
                    default:
                        Check(json.StartsWith("{\"full_text_extract\": \"", StringComparison.Ordinal) && json.EndsWith("\", \"office\": \"General\", \"pages\": [1, 2]}", StringComparison.Ordinal),
                            $"the one-line answer keeps its spaces after commas and colons, its keys in order: {json}");
                        break;
                }

                Check(((string)manifest[i]["page"]!).Contains("DejaVu", StringComparison.Ordinal), $"record {i}: drawn in the font with Arabic, not in features.ttf ({manifest[i]["page"]})");
            }

            var transcripts = TuningDataFormats.Read(result.Data).ToList();
            Check(transcripts.Count == 6, $"the tuning reader reads {transcripts.Count} records");
            foreach (var transcript in transcripts)
            {
                var images = transcript.Messages.SelectMany(m => m.Parts).OfType<ChatImage>().ToList();
                var decoded = ImageCodecs.Get("jpeg").Decode(images.Single().Data.Span);
                Check(decoded.Width == 620 && decoded.Height >= 877, $"its page decodes, {decoded.Width}x{decoded.Height}");
            }
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    private static void SyntheticRepeatable(Device device)
    {
        string folder = SyntheticFolder("repeat");
        try
        {
            string input = ShareGptInput(folder);
            string Run(string name, int workers, int seed, bool zip = false)
            {
                var options = SyntheticOptions(folder, workers: workers, seed: seed) with { Zip = zip };
                return SyntheticPages.Write(input, Path.Combine(folder, name, "pages.jsonl"), options).Data;
            }

            string one = Run("one", 1, 7), many = Run("many", 4, 7), other = Run("other", 4, 8);
            Check(File.ReadAllText(one) == File.ReadAllText(many), "the records the same on one worker and four");
            var names = Directory.GetFiles(Path.Combine(folder, "one", "pages")).Select(Path.GetFileName).Order(StringComparer.Ordinal).ToArray();
            Check(names.Length == 6 && names.All(n => File.ReadAllBytes(Path.Combine(folder, "one", "pages", n!)).SequenceEqual(File.ReadAllBytes(Path.Combine(folder, "many", "pages", n!)))),
                "every image the same bytes");
            Check(File.ReadAllText(one) != File.ReadAllText(other), "another seed, other pages");

            string zipped = Run("zipped", 2, 7, zip: true);
            string zipPath = Path.ChangeExtension(zipped, ".zip");
            using (var archive = ZipFile.OpenRead(zipPath))
            {
                Check(archive.Entries.Count == 6 && archive.Entries.All(e => e.FullName.StartsWith("pages/", StringComparison.Ordinal)), $"{archive.Entries.Count} pages in the zip");
            }

            Check(!Directory.Exists(Path.Combine(folder, "zipped", "pages")), "no image folder beside a zip");
            var transcripts = TuningDataFormats.Read(zipped, options: new TuningDataOptions { Images = zipPath }).ToList();
            Check(transcripts.Count == 6 && transcripts.All(t => t.Messages.SelectMany(m => m.Parts).OfType<ChatImage>().Count() == 1), "read back with the zip as the images root");
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    private static void SyntheticFormats(Device device)
    {
        string folder = SyntheticFolder("formats");
        try
        {
            string text = Path.Combine(folder, "letters.txt");
            File.WriteAllText(text, "الحمد لله وحده\nوبعد فهذا قرار.\n---\n\n---\nSecond document, in English.\n", new UTF8Encoding(false));
            Check(SyntheticRecordFormats.Detect(text).Name == "text", "a .txt is plain text");
            var options = SyntheticOptions(folder, variants: 1) with { Parts = SyntheticPageParts.Empty, AnswerKey = "text", Prompt = "Read the page." };
            var result = SyntheticPages.Write(text, Path.Combine(folder, "from-text.jsonl"), options);
            Check(result.Records == 2 && result.Pages == 2, $"two documents (the empty one passed over): {result.Records} records, {result.Pages} pages");
            var first = JsonNode.Parse(File.ReadLines(result.Data).First())!;
            Check((string)first["conversations"]![0]!["value"]! == "<image>Read the page." && JsonNode.Parse((string)first["conversations"]![1]!["value"]!)!["text"]!.ToString() == "الحمد لله وحده\nوبعد فهذا قرار.",
                "written as ShareGPT, the prompt asked, the drawn text under the answer key");

            string chat = Path.Combine(folder, "chat.jsonl");
            File.WriteAllText(chat, SyntheticPages.Json(new JsonObject
            {
                ["messages"] = new JsonArray(
                    new JsonObject { ["role"] = "user", ["content"] = new JsonArray(new JsonObject { ["type"] = "image", ["path"] = "a.png" }, new JsonObject { ["type"] = "text", ["text"] = "Read it." }) },
                    new JsonObject { ["role"] = "assistant", ["content"] = "Plain answer line one.\nLine two." }),
            }) + "\n", new UTF8Encoding(false));
            Check(SyntheticRecordFormats.Detect(chat).Name == "messages", "a messages record");
            var written = SyntheticPages.Write(chat, Path.Combine(folder, "from-chat.jsonl"), options with { AnswerKey = null });
            var transcript = TuningDataFormats.Read(written.Data).Single();
            var parts = transcript.Messages[0].Parts;
            Check(parts.OfType<ChatImage>().Count() == 1 && parts.OfType<ChatText>().Any(t => t.Text.Contains("Read it.", StringComparison.Ordinal)),
                "the old image part replaced by the page, the question kept");
            Check(transcript.Messages[^1].Parts.OfType<ChatText>().Single().Text == "Plain answer line one.\nLine two.", "a plain answer is the drawn text");
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    private static void SyntheticParts(Device device)
    {
        string folder = SyntheticFolder("parts");
        try
        {
            File.WriteAllText(Path.Combine(folder, "names.txt"), "سعد\n\nخالد\n", new UTF8Encoding(false));
            var parts = SyntheticPageParts.FromJson(JsonNode.Parse("""
                {
                  "headerEnd": [["N {digits:4}", "R {number:10-12}", "P {pick:x|y}", "D {date:yyyy-MM-dd}", "H {hijri:d/M/yyyy}", "F {field:doc}", "G {field:missing}", "L {line:names.txt}", "{{brace}}"]],
                  "footers": [["never"]],
                  "chances": {"footer": 0},
                  "digits": "٠١٢٣٤٥٦٧٨٩",
                  "nativeDigits": 0
                }
                """)!.AsObject(), folder);
            var options = SyntheticOptions(folder, variants: 1) with { Parts = parts, Scans = ["none"], DateFrom = new DateTime(2025, 3, 1), DateTo = new DateTime(2025, 3, 1) };
            string answer = SyntheticPages.Json(new JsonObject { ["full_text"] = "Body text.", ["doc"] = "D-9" });
            var page = SyntheticPages.Make(answer, options);
            var header = page.Text.Split('\n');
            Check(header[0].Length == 6 && header[0][2..].All(char.IsAsciiDigit), $"digits: {header[0]}");
            Check(header[1] is "R 10" or "R 11" or "R 12" && header[2] is "P x" or "P y", $"number and pick: {header[1]}, {header[2]}");
            Check(header[3] == "D 2025-03-01" && header[4] == "H 1/9/1446", $"the page's date, Gregorian and Umm al-Qura: {header[3]}, {header[4]}");
            Check(header[5] == "F D-9" && !page.Text.Contains("G ", StringComparison.Ordinal), "a field filled, a line with a missing field left out");
            Check(header[6] is "L سعد" or "L خالد" && header[7] == "{brace}" && header[8] == "Body text.", $"a line of a file, braces: {header[6]}, {header[7]}");
            Check(!page.Text.Contains("never", StringComparison.Ordinal), "a part at chance 0 is never drawn");
            Check(SyntheticPages.Make(answer, options).Text == page.Text && SyntheticPages.Make(answer, options, variant: 1).Text != page.Text, "the same page for the same variant, another for another");

            var native = SyntheticPages.Make(answer, options with { Parts = parts with { NativeDigits = 1 } });
            Check(native.Text.Split('\n')[3] == "D ٢٠٢٥-٠٣-٠١" && native.Text.Contains("Body text.", StringComparison.Ordinal), $"the language's digits in the parts, not in the body: {native.Text.Split('\n')[3]}");

            foreach (var (json, why) in new[]
            {
                ("""{"header": [["x"]]}""", "an unknown key"),
                ("""{"footers": [["{nope:1}"]]}""", "an unknown slot"),
                ("""{"footers": [["{digits"]]}""", "a slot not closed"),
                ("""{"chances": {"footer": 2}}""", "a chance above 1"),
                ("""{"chances": {"body": 1}}""", "a chance of no part"),
                ("""{"digits": "0123"}""", "digits not ten"),
                ("""{"nativeDigits": 0.5}""", "native digits with no digits"),
            })
            {
                Throws<InvalidDataException>(() => SyntheticPageParts.FromJson(JsonNode.Parse(json)!.AsObject()), why);
            }

            Throws<ArgumentException>(() => SyntheticPages.Make(answer, options with { Parts = SyntheticPageParts.FromJson(JsonNode.Parse("""{"footers": [["{digits:99}"]]}""")!.AsObject()) }), "digits:99");
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    private static void SyntheticSkips(Device device)
    {
        string folder = SyntheticFolder("skips");
        try
        {
            string Record(string text) => SyntheticPages.Json(new JsonObject
            {
                ["conversations"] = new JsonArray(new JsonObject { ["from"] = "human", ["value"] = "<image>" }, new JsonObject { ["from"] = "gpt", ["value"] = text }),
                ["images"] = new JsonArray("x.png"),
            });

            string input = Path.Combine(folder, "mixed.jsonl");
            File.WriteAllLines(input, [Record("نص عربي سليم"), Record("漢字のページ"), Record("   "), Record("Latin text")], new UTF8Encoding(false));
            var options = SyntheticOptions(folder, variants: 2) with { Parts = SyntheticPageParts.Empty };
            var result = SyntheticPages.Write(input, Path.Combine(folder, "out.jsonl"), options);
            Check(result.Records == 4 && result.Pages == 4 && result.Skips.Count == 2, $"{result.Pages} pages, left out: {string.Join(" | ", result.Skips)}");
            Check(result.Skips.Any(s => s.Contains("U+6F22", StringComparison.Ordinal) && s.Contains("line 2", StringComparison.Ordinal)) && result.Skips.Any(s => s.Contains("empty", StringComparison.Ordinal)),
                "each said why and where");

            var arabicOnly = SyntheticPages.Make("نص عربي", options);
            Check(arabicOnly.Description.Contains("DejaVu", StringComparison.Ordinal), $"an Arabic page drawn in the font with Arabic ({arabicOnly.Description})");

            string none = Path.Combine(folder, "none.jsonl");
            File.WriteAllLines(none, [Record("漢字")], new UTF8Encoding(false));
            Throws<InvalidDataException>(() => SyntheticPages.Write(none, Path.Combine(folder, "none-out.jsonl"), options), "every record left out");
            Throws<ArgumentException>(() => SyntheticPages.Make("x", options with { Style = options.Style with { Fonts = [] } }), "no font");
            Throws<NotSupportedException>(() => SyntheticPages.Make("x", options with { Layouts = ["nope"] }), "an unknown layout");
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    private static void SyntheticRegistries(Device device)
    {
        Check(new[] { "sharegpt", "messages", "text" }.All(SyntheticRecordFormats.Names.Contains), $"formats {string.Join(", ", SyntheticRecordFormats.Names)}");
        Check(new[] { "digits", "number", "pick", "field", "line", "date", "hijri" }.All(PagePartFillers.Names.Contains), $"slots {string.Join(", ", PagePartFillers.Names)}");
        Throws<NotSupportedException>(() => SyntheticRecordFormats.Get("nope"), "an unknown format");

        PagePartFillers.Register(new FixedFiller());
        try
        {
            var parts = SyntheticPageParts.FromJson(JsonNode.Parse("""{"footers": [["{pick:a} {digits:2}"]]}""")!.AsObject());
            var page = SyntheticPages.Make("Body.", SyntheticOptions(".", variants: 1) with { Parts = parts, Scans = ["none"] });
            string footer = page.Text.Split('\n')[^1];
            Check(footer.StartsWith("PICKED ", StringComparison.Ordinal) && footer.Length == "PICKED ".Length + 2, $"the app's pick, the library's digits: {footer}");
        }
        finally
        {
            PagePartFillers.Unregister("pick");
        }

        Check(PagePartFillers.Get("pick").Summary.StartsWith("{pick:", StringComparison.Ordinal), "unregistered: the library's pick again");
    }

    private sealed class FixedFiller : IPagePartFiller
    {
        public string Name => "pick";

        public string Summary => "always PICKED";

        public string? Fill(string? argument, PagePartContext context) => "PICKED";
    }

    private static void SyntheticStyle(Device device)
    {
        var style = SyntheticPages.Style(new PageStyle { Fonts = [SubsetFace()] }, "width=800, size=20..30, spacing=1.2, rule=0, stamp=1, color=false");
        Check(style.Width == 800 && style.BodySize == (20, 30) && style.LineSpacing == (1.2f, 1.2f) && style.Rule == 0 && style.Stamp == 1 && !style.Color && style.Height == 1754,
            "the settings given, the others as they were");
        var cropping = SyntheticPages.Style(style, "crop=1, crop-padding=4..6");
        Check(cropping.Crop == 1 && cropping.CropPadding == (4, 6) && style.Crop == 0, "crop and crop-padding are read; pages are whole by default");
        foreach (string bad in new[] { "nope=1", "size=30..20", "rule=2", "width=10", "color=maybe", "crop=2", "crop-padding=5..1" })
        {
            Throws<ArgumentException>(() => SyntheticPages.Style(style, bad), bad);
        }

        // The shapes layout's settings go into the style's options; every pen's and binding's key is known.
        var shaped = SyntheticPages.Style(style, "pen=ballpoint, pen-wobble=0.2..0.4, bind=sequence, take=1:rest, blank=0.1, blank-at=3..18, blue-pen=0.3, cell-align=center, stroke=0.06");
        Check(shaped.Options.Count == 9 && shaped.Options["pen"] == "ballpoint" && shaped.Options["take"] == "1:rest" && shaped.Options["blank-at"] == "3..18" && shaped.Options["PEN-WOBBLE"] == "0.2..0.4"
              && shaped.Width == style.Width && style.Options.Count == 0, $"the shapes layout's settings in the options: {string.Join(", ", shaped.Options)}");
        Check(SyntheticPages.StyleKeys.Contains("cell-align") && new[] { "pen-wobble", "pen-tilt", "take", "blank", "blank-at" }.All(SyntheticPages.KindStyleKeys().Contains),
            $"the keys: {string.Join(", ", SyntheticPages.StyleKeys)}; the kinds': {string.Join(", ", SyntheticPages.KindStyleKeys())}");
        ThrowsNaming<ArgumentException>(() => SyntheticPages.Style(style, "nope=1"), "an unknown key", "width", "cell-align", "pen-wobble", "blank-at");
        foreach (string bad in new[] { "pen=nope", "bind=nope", "blue-pen=2", "cell-align=sideways", "pen-wobble=abc", "pen-pressure=0.95", "take=0", "take=rest:rest", "blank=1.5", "blank-at=0", "stroke=5", "least-size=2" })
        {
            Throws<ArgumentException>(() => SyntheticPages.Style(style, bad), bad);
        }

        // The letter's ornaments: into the options, a profile list given again adding to it; bad ones refused, named.
        var ornate = SyntheticPages.Style(style,
            "emblem-shapes=emblem-star,emblem-shapes=emblem-seal|emblem-box,stamp-shapes=stamp-oval,stamp-turn=-5..5,stamp-ink=0.3,stamp-black=0.5,signature=0.8,signature-pen=ideal,emblem-pen=ideal,stamp-pen=ballpoint");
        Check(ornate.Options.Count == 9 && ornate.Options["emblem-shapes"] == "emblem-star|emblem-seal|emblem-box" && ornate.Options["stamp-shapes"] == "stamp-oval"
              && ornate.Options["stamp-turn"] == "-5..5" && ornate.Options["signature-pen"] == "ideal" && style.Options.Count == 0, $"the letter's settings in the options: {string.Join(", ", ornate.Options)}");
        Check(SyntheticPages.Style(ornate, "emblem-shapes=emblem-rings").Options["emblem-shapes"] == "emblem-rings", "a later settings text replaces a list");
        Check(new[] { "emblem-shapes", "stamp-shapes", "signature-shapes", "emblem-pen", "stamp-pen", "signature-pen", "stamp-turn", "stamp-ink", "stamp-black", "signature" }.All(SyntheticPages.StyleKeys.Contains),
            "the letter's keys are known");
        foreach (var (bad, named) in new[]
        {
            ("emblem-shapes=nope", "emblem-shapes"), ("stamp-shapes=stamp-oval||stamp-ring", "stamp-oval"), ("signature-shapes=scribble@2", "chance"), ("stamp-pen=nope", "stamp-pen"),
            ("signature-pen=nope", "signature-pen"), ("stamp-turn=500", "stamp-turn"), ("stamp-ink=2", "stamp-ink"), ("stamp-black=x", "stamp-black"), ("signature=1.5", "signature"),
        })
        {
            ThrowsNaming<ArgumentException>(() => SyntheticPages.Style(style, bad), bad, named);
        }

        var letters = new SyntheticPageOptions { Style = new PageStyle { Fonts = [SubsetFace()], Width = 400, Height = 300, BodySize = (10, 12) }, Scans = ["none"], Layouts = ["letter"] };
        Throws<ArgumentException>(() => SyntheticPages.Make("Body.", letters with { Style = letters.Style with { Options = new Dictionary<string, string> { ["stamp-ink"] = "x" } } }),
            "a bad letter setting given in code, refused before the first page");

        var options = new SyntheticPageOptions { Style = new PageStyle { Fonts = [SubsetFace()], Width = 400, Height = 300, BodySize = (10, 12) }, Scans = ["none"] };
        foreach (string newLine in new[] { "\n", "\r\n" })
        {
            string answer = "{" + newLine + "  \"full_text\": \"Body text.\"," + newLine + "  \"office\": \"General\"" + newLine + "}";
            Check(SyntheticPages.Make(answer, options).Answer == answer, $"an answer with {(newLine.Length == 1 ? "\\n" : "\\r\\n")} comes back as it was, line endings included");
        }

        // A page cut to its drawn parts: smaller, the same text, and every bit of ink kept (nothing drawn is outside the box).
        const string Short = "{\"full_text\": \"Body text.\"}";
        var plain = options with { Layouts = ["plain"], Parts = SyntheticPageParts.Empty };              // only the line: no rule or header
        var whole = SyntheticPages.Make(Short, plain);
        var cut = SyntheticPages.Make(Short, plain with { Style = plain.Style with { Crop = 1, CropPadding = (4, 4) } });
        static int Ink(ImageData image) => image.Pixels.Count(v => v < 0.5f);       // the strokes' pixels, not the paper's tint
        Check(cut.Image.Width < whole.Image.Width && cut.Image.Height < whole.Image.Height && cut.Text == whole.Text && cut.Description.Contains("cut to", StringComparison.Ordinal),
            $"the cut page is {cut.Image.Width} x {cut.Image.Height} of {whole.Image.Width} x {whole.Image.Height}, its text {cut.Text}");
        Check(Ink(whole.Image) > 0 && Ink(cut.Image) == Ink(whole.Image), $"the cut page keeps every stroke: {Ink(cut.Image)} of {Ink(whole.Image)} dark pixels");
        Check(cut.Image.Width < whole.Image.Width / 2, $"a short line is cut to its ink, not to its column: {cut.Image.Width} of {whole.Image.Width} pixels wide");
        Check(SyntheticPages.Make(Short, plain with { Style = plain.Style with { CropPadding = (1, 2) } }).Image.Pixels.SequenceEqual(whole.Image.Pixels), "without crop, the padding changes nothing");

        // Shape profiles: one drawn per page from a seed of its own (a letter page is drawn as it was), given to the layout.
        Check(whole.Shapes == "none" && SyntheticPages.Make(Short, plain with { Shapes = ["grid", "boxed"] }).Image.Pixels.SequenceEqual(whole.Image.Pixels),
            "shapes leave a plain page as it was");
        var shapes = plain with { Layouts = ["shapes"], Shapes = ["grid=auto x 2", "boxed"], Style = SyntheticPages.Style(plain.Style, "pen=ballpoint,cell-align=start") };
        var drawn = Enumerable.Range(0, 6).Select(v => SyntheticPages.Make(Short, shapes, variant: v)).ToList();
        Check(drawn.All(p => p.Layout == "shapes" && p.Text == "Body text." && p.Description.StartsWith("shapes:", StringComparison.Ordinal) && p.Description.Contains("pen ballpoint", StringComparison.Ordinal))
              && drawn.Select(p => p.Shapes).Distinct().Count() == 2, $"the shapes drawn per page: {string.Join(", ", drawn.Select(p => p.Shapes))}");
        Throws<ArgumentException>(() => SyntheticPages.Make(Short, shapes with { Shapes = ["grid=3x4,nope=1"] }), "a profile with an unknown option, refused before the first page");
        Throws<NotSupportedException>(() => SyntheticPages.Make(Short, shapes with { Shapes = ["nope"] }), "an unknown profile");
        Throws<ArgumentException>(() => SyntheticPages.Make(Short, shapes with { Shapes = [] }), "no profile");
        Throws<ArgumentException>(() => SyntheticPages.Make(Short, shapes with { Style = shapes.Style with { Options = new Dictionary<string, string> { ["pen-wobble"] = "x", ["pen"] = "ballpoint" } } }),
            "a bad pen setting given in code, refused before the first page");

    }

    private static (int Code, string Out, string Err) SynthCli(params string[] args)
    {
        var output = new StringWriter();
        var error = new StringWriter();
        int code = Idrak.Cli.CommandLine.Run([.. args, "-C", Path.Combine(Path.GetTempPath(), "idrak-cli-synth-no-config.json")], output, error);
        return (code, output.ToString(), error.ToString());
    }

    private static void SyntheticCli(Device device)
    {
        string folder = SyntheticFolder("cli");
        try
        {
            string input = ShareGptInput(folder);
            string fonts = Path.Combine(folder, "fonts");
            Directory.CreateDirectory(fonts);
            File.Copy(FontData("dejavu-sans-subset.ttf"), Path.Combine(fonts, "dejavu.ttf"));
            string parts = Path.Combine(folder, "parts.json");
            File.WriteAllText(parts, PartsJson, new UTF8Encoding(false));
            string[] common = ["--fonts", fonts, "--parts", parts, "--page", "width=620,height=877,size=14..18", "--seed", "3", "-j"];
            var (code, output, error) = SynthCli(["data", "synth", input, "-o", Path.Combine(folder, "a", "pages.jsonl"), "-n", "2", "--scan", "office", "--scan", "none", .. common]);
            Check(code == 0, $"exit {code}: {error}");
            var json = JsonNode.Parse(output)!;
            Check((int)json["pages"]! == 6 && (int)json["records"]! == 3 && File.ReadAllLines((string)json["data"]!).Length == 6 && Directory.GetFiles((string)json["images"]!).Length == 6,
                $"6 pages written: {output}");
            var manifest = File.ReadAllLines((string)json["manifest"]!).Select(l => JsonNode.Parse(l)!).ToList();
            Check(manifest.All(m => (int)m["width"]! == 620) && manifest.Select(m => (string)m["scan"]!).Any(s => s.Length == 0),
                "the page settings and the scans given (none among them)");

            var alias = SynthCli(["synth", input, "-o", Path.Combine(folder, "b", "pages.jsonl"), "-n", "2", "--scan", "office", "--scan", "none", .. common]);
            Check(alias.Code == 0, $"synth is data synth: exit {alias.Code} {alias.Err}");
            Check(File.ReadAllLines(Path.Combine(folder, "b", "pages.jsonl")).SequenceEqual(File.ReadAllLines(Path.Combine(folder, "a", "pages.jsonl"))),
                "the same seed, the same records");

            var shaped = SynthCli(["data", "synth", input, "-o", Path.Combine(folder, "s", "pages.jsonl"), "-n", "1", "--layout", "shapes", "--scan", "none",
                "--shapes", "grid=auto x 3..5,heavy-every=2,heavy-width=1.5..2.5", "--shapes", "ruled", "--fonts", fonts,
                "--page", "width=620,height=877,size=14..18,pen=ballpoint,blank=0.2,take=1:rest", "--seed", "3", "-j"]);
            Check(shaped.Code == 0, $"--shapes: exit {shaped.Code}: {shaped.Err}");
            var shapedManifest = File.ReadAllLines((string)JsonNode.Parse(shaped.Out)!["manifest"]!).Select(l => JsonNode.Parse(l)!).ToList();
            Check(shapedManifest.Count == 3 && shapedManifest.All(m => (string)m["layout"]! == "shapes" && (string)m["shapes"]! is "grid=auto x 3..5,heavy-every=2,heavy-width=1.5..2.5" or "ruled"
                    && ((string)m["page"]!).Contains("pen ballpoint", StringComparison.Ordinal)),
                $"the shapes and pen recorded in the manifest: {string.Join(" | ", shapedManifest.Select(m => m["shapes"]))}");

            // A mark on every page: its words are no part of the records' text; the manifest says what is drawn and where it stands
            // on the image, turned with the page by its look.
            var drawn = new List<List<JsonNode>>();
            foreach (string look in (string[])["none", "rotate=5"])
            {
                string name = look.Replace('=', '-');
                var marked = SynthCli(["data", "synth", input, "-o", Path.Combine(folder, name, "pages.jsonl"), "-n", "1", "--layout", "plain", "--scan", look, "--watermark-words", "NORTH, OFFICE",
                    "--watermark-shapes", "watermark=words,at=0.6:0.1,size=0.3:0.2,turn=20", "--fonts", fonts, "--page", "width=620,height=877,size=14..18,watermark=1", "--seed", "3", "-j"]);
                Check(marked.Code == 0, $"--watermark-words: exit {marked.Code}: {marked.Err}");
                var made = JsonNode.Parse(marked.Out)!;
                Check(!File.ReadAllText((string)made["data"]!).Contains("NORTH", StringComparison.Ordinal), "the mark's words are not the page's");
                drawn.Add([.. File.ReadAllLines((string)made["manifest"]!).Select(l => JsonNode.Parse(l)!["drawn"]!)]);
            }

            Check(drawn[0].Zip(drawn[1]).All(pages =>
            {
                static double[] Box(JsonNode page) => page.AsArray().Where(d => (string)d!["kind"]! == "watermark").ToList() is [var only] ? [.. only!["box"]!.AsArray().Select(n => (double)n!)] : [0, 0, 0, 0];
                double[] flat = Box(pages.First), turned = Box(pages.Second);
                // Counterclockwise by 5 degrees about the page's middle, what stands right of it and above goes up and to the left.
                double cos = Math.Cos(5 * Math.PI / 180), sin = Math.Sin(5 * Math.PI / 180), dx = flat[0] + flat[2] / 2 - 310, dy = flat[1] + flat[3] / 2 - 438.5;
                double x = 310 + dx * cos + dy * sin, y = 438.5 - dx * sin + dy * cos;
                // (The box round a turned mark is that of its ink: its middle is near where the mark's went.)
                return flat[2] > 60 && Math.Abs(turned[0] + turned[2] / 2 - x) < 6 && Math.Abs(turned[1] + turned[3] / 2 - y) < 6;
            }), $"the marks' boxes: {string.Join(' ', drawn.SelectMany(d => d.Select(n => n.ToJsonString())))}");
            Check(manifest.All(m => m["drawn"]!.AsArray() is { Count: > 0 } parts && parts.Any(p => p!["lines"] is not null) && !parts.Any(p => (string)p!["kind"]! == "watermark")), "every page says its parts, and one without a mark no mark");

            foreach (var (args, why) in new (string[], string)[]
            {
                (["data", "synth", input, "-o", Path.Combine(folder, "m.jsonl"), "--fonts", fonts, "--watermark-pictures", Path.Combine(folder, "gone")], "a folder of marks that is not there"),
                (["data", "synth", input, "-o", Path.Combine(folder, "c.jsonl")], "no --fonts"),
                (["data", "synth", Path.Combine(folder, "gone.txt"), "-o", Path.Combine(folder, "c.jsonl"), "--fonts", fonts], "a missing records file"),
                (["data", "synth", input, "-o", Path.Combine(folder, "c.jsonl"), "--fonts", Path.Combine(folder, "nope")], "a missing fonts folder"),
                (["data", "synth", input, "-o", Path.Combine(folder, "c.jsonl"), "--fonts", fonts, "--page", "nope=1"], "an unknown page setting"),
                (["data", "synth", input, "-o", Path.Combine(folder, "c.jsonl"), "--fonts", fonts, "--scan", "nope"], "an unknown scan profile"),
                (["data", "synth", input, "-o", Path.Combine(folder, "c.jsonl"), "--fonts", fonts, "--shapes", "nope"], "an unknown shape profile"),
                (["data", "synth", input, "-o", Path.Combine(folder, "c.jsonl"), "--fonts", fonts, "--shapes", "grid=3x4,nope=1"], "a shape profile with an unknown option"),
                (["data", "synth", input, "-o", Path.Combine(folder, "c.jsonl"), "--fonts", fonts, "--page", "pen-wobble=abc"], "a bad pen setting"),
            })
            {
                var bad = SynthCli(args);
                Check(bad.Code == 2 && bad.Err.Length > 0 && (why != "a missing records file" || bad.Err.Contains("is not there", StringComparison.Ordinal)),
                    $"{why}: exit {bad.Code}, {bad.Err.Trim()}");
            }

            Throws<FileNotFoundException>(() => SyntheticRecordFormats.Detect(Path.Combine(folder, "gone.txt")), "the library says a missing file is missing");
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }
}
