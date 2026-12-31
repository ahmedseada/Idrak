// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text;
using System.Text.Json.Nodes;
using Idrak.Imaging;
using Idrak.Text;

// idrak data measure, and the round trip: pages drawn with known settings, measured, give those settings back.
internal abstract partial class DesktopTests : Tests
{
    private static readonly (string Name, Action<Device> Run)[] DataMeasureGroup =
    [
        ("data measure: pages drawn with known fonts, sizes, ink and page size, as vector documents and as scans, measure as those settings: every size, ink and page within them, each font at its share", MeasuredRoundTrip),
        ("data measure: the command writes the statistics file and the summary (text, JSON, Arabic), lists the measures, samples, names files only when asked, and refuses what it does not take", DataMeasureCommandRuns),
    ];

    private static string MeasuredLetters(string folder, int count)
    {
        string input = Path.Combine(folder, "letters.txt");
        File.WriteAllText(input, string.Join("\n---\n", Enumerable.Range(1, count).Select(i => $"Report {i}: the new line is ready.\nThe team meets on day {i} of the month to plan the next steps.\nPlease send the figures by then.")) + "\n", new UTF8Encoding(false));
        return input;
    }

    private static void MeasuredRoundTrip(Device device)
    {
        CpuOnly(device);
        const float Dpi = 150, Least = 14, Most = 18;
        string folder = SyntheticFolder("measure-round");
        try
        {
            var fonts = new[] { SubsetFace(), FontFormats.Read(FontData("extension/source-sans-3.ttf")).Single() };
            var options = new SyntheticPageOptions
            {
                Style = new PageStyle { Fonts = fonts, Width = 620, Height = 877, BodySize = (Least, Most), Ink = (0.6f, 0.9f), Color = false, Margin = (0.1f, 0.1f) },
                Variants = 4, Seed = 11, Layouts = ["plain"], Scans = ["none"], Output = SyntheticPageOutput.VectorDocuments, Dpi = Dpi, PagesPerDocument = 7,
            };
            string input = MeasuredLetters(folder, 40);
            var made = SyntheticPages.Write(input, Path.Combine(folder, "vector", "pages.jsonl"), options);
            var statistics = PageMeasurer.Measure([made.Images]).Statistics;
            var (page, text) = (statistics.Measure("page")!, statistics.Measure("fonts")!);
            Check(statistics.Pages == 160 && statistics.Files == 23 && page.Column("source")!.Share("drawn") == 1, $"{statistics.Pages} pages in {statistics.Files} documents, {string.Join(", ", page.Column("source")!.Words)}");
            var (width, size, ink) = (page.Column("width")!, text.Column("size")!, text.Column("ink")!);
            Check(Math.Abs(width.Least - 620 * 72 / Dpi) < 0.02 && Math.Abs(width.Most - 620 * 72 / Dpi) < 0.02 && page.Column("height")!.Least >= 877 * 72 / Dpi - 0.02, $"the pages' size: {width.Least} to {width.Most} by {page.Column("height")!.Least}");

            // The range asked, filled: nothing outside it, and the ends nearly met by 160 pages.
            double least = Least * 72 / Dpi, most = Most * 72 / Dpi;
            Check(size.Least >= least - 0.02 && size.Most <= most + 0.02 && size.Least < least + 0.15 && size.Most > most - 0.15 && Math.Abs(size.Mean - (least + most) / 2) < 0.12, $"sizes {size.Least} to {size.Most}, {size.Mean:F2} on the mean, of {least} to {most}");
            Check(ink.Least >= 0.59 && ink.Most <= 0.91 && ink.Least < 0.65 && ink.Most > 0.85 && text.Column("colour")!.Share("none") == 1, $"ink {ink.Least} to {ink.Most}");
            var families = text.Column("family")!;
            Check(families.Words.Count == 2 && families.Words.All(w => w.Weight / families.Weight is > 0.38 and < 0.62) && text.Column("embedded")!.Share("embedded") == 1, $"two fonts, one page in two each: {string.Join(", ", families.Words)}");
            Check(text.Column("scale")!.Bins is [{ Value: 1 }] && text.Column("turn")!.Bins is [{ Value: 0 }], "one size a page, no line turned");
            int letters = File.ReadAllText(input).Split("---").Sum(t => t.Count(c => !char.IsWhiteSpace(c)));
            Check(text.Weight == 4 * letters, $"{text.Weight} characters of {4 * letters}");
            Check(statistics.Samples.Count == 160 && statistics.Samples.All(s => s.Weight == 1 && s.Of("fonts")!.Count == 1), "every page kept whole, one font each");

            // The same pages as a scanner makes them: images of the page at the resolution asked, their text a hidden layer.
            made = SyntheticPages.Write(input, Path.Combine(folder, "scanned", "pages.jsonl"), options with { Output = SyntheticPageOutput.ScannedDocuments, Variants = 1, PagesPerDocument = 1 });
            var scanned = PageMeasurer.Measure([made.Images]).Statistics;
            var scan = scanned.Measure("page")!;
            Check(scanned.Pages == 40 && scan.Column("source")!.Share("scan") == 1 && scan.Column("pixels-wide")!.Bins is [{ Value: 620 }] && scan.Column("dpi")!.Bins is [{ Value: 150 }] && scanned.Measure("fonts")!.Pages == 0
                  && scanned.Measure("fonts")!.Unknown is [{ Weight: 40 }], $"scans: {string.Join(", ", scan.Column("source")!.Words)}, {string.Join(", ", scan.Column("dpi")!.Bins)}");
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    // A measure named as a detector's would be, that tells the settings it is read with.
    private sealed class AreasToy(Action<IReadOnlyDictionary<string, string>> read) : IPageMeasure
    {
        public string Name => "areas";

        public string Summary => "a toy";

        public string Of => "areas";

        public PageMeasureReads Reads => PageMeasureReads.Content;

        public IReadOnlySet<string> Keys { get; } = new OptionKeys("model");

        public IReadOnlyList<MeasuredColumn> Columns { get; } = [MeasuredColumn.Word("kind", "a kind")];

        public PageMeasureSettings Read(IReadOnlyDictionary<string, string> options)
        {
            read(options);
            return new PageMeasureSettings(options);
        }

        public void Measure(MeasuredPage page, PageMeasureSettings settings, MeasuredRows rows)
        {
        }
    }

    private static void DataMeasureCommandRuns(Device device)
    {
        CpuOnly(device);
        string folder = SyntheticFolder("measure-cli");
        try
        {
            string input = MeasuredLetters(folder, 4), pages = Path.Combine(folder, "in", "pages.jsonl"), fonts = Path.Combine(folder, "fonts"), stats = Path.Combine(folder, "out", "stats.json");
            Directory.CreateDirectory(fonts);
            File.Copy(FontData("dejavu-sans-subset.ttf"), Path.Combine(fonts, "dejavu.ttf"));
            var drawn = SynthCli("data", "synth", input, "-o", pages, "--fonts", fonts, "--format", "pdf-vector", "--layout", "plain", "-n", "2");
            Check(drawn.Code == 0, $"synth: {drawn.Err}");
            string documents = Path.Combine(folder, "in", "pages");
            File.WriteAllText(Path.Combine(documents, "damaged.pdf"), "%PDF-1.4\nnothing");

            var (code, output, error) = SynthCli("data", "measure", documents, "-o", stats);
            Check(code == 0 && File.Exists(stats) && output.Contains("DejaVuSans 100%", StringComparison.Ordinal) && output.Contains("8 pages of 8 in 9 files measured", StringComparison.Ordinal)
                  && output.Contains("left out: a damaged file (1)", StringComparison.Ordinal) && output.Contains("damaged.pdf", StringComparison.Ordinal), $"exit {code}: {output} {error}");
            var statistics = PageStatistics.Read(stats);
            string file = File.ReadAllText(stats);
            Check(statistics.Pages == 8 && statistics.Sources.Count == 0 && !file.Contains("damaged.pdf", StringComparison.Ordinal) && !file.Contains("figures", StringComparison.OrdinalIgnoreCase), "the file names no file and holds no text");

            var json = SynthCli("data", "measure", documents, "-j", "--measures", "fonts", "--set", "fonts.grey=0.5", "--sample", "3", "--seed", "2", "--keep", "2", "--name-files", "-o", stats);
            var said = JsonNode.Parse(json.Out)!;
            Check(json.Code == 0 && (int)said["pages"]! == 3 && (int)said["found"]! == 8 && said["measures"]!.AsObject().Select(m => m.Key).SequenceEqual(["fonts"]) && (double)said["measures"]!["fonts"]!["columns"]!["size"]!["median"]! > 8
                  && (int)said["kept"]! == 2 && PageStatistics.Read(stats).Sources.Count == 9, $"exit {json.Code}: {json.Out} {json.Err}");

            // Nobody gave a detector: the measure of one is left out, unless it is asked for; the list shows it all the same.
            Check(statistics.Measure("areas") is null && !output.Contains("areas", StringComparison.Ordinal), $"without a detector: {output}");
            var asked = SynthCli("data", "measure", documents, "--measures", "areas");
            Check(asked.Code == 0 && asked.Out.StartsWith("areas not known on 8 of 8 pages (100%): no detector was given", StringComparison.Ordinal), $"asked for by name: exit {asked.Code}: {asked.Out}");

            // A detector's model is for the measure "areas": refused when it is not there, given to it as it is written (a path may hold a comma).
            string model = Path.Combine(folder, "a, b=c", "model.bin");
            var refusedModel = SynthCli("data", "measure", documents, "--detector", model);
            Check(refusedModel.Code == 2 && refusedModel.Err.Contains("areas", StringComparison.Ordinal) && refusedModel.Err.Contains("model.bin is not there", StringComparison.Ordinal), $"--detector with no such model: exit {refusedModel.Code}: {refusedModel.Err}");
            string? given = null;
            PageMeasures.Register(new AreasToy(options => given = options.GetValueOrDefault("model")));
            try
            {
                var detected = SynthCli("data", "measure", documents, "--detector", model, "--set", "fonts.grey=0.2");
                Check(detected.Code == 0 && given == model, $"--detector: exit {detected.Code}: '{given}' {detected.Err}");
            }
            finally
            {
                PageMeasures.Unregister("areas");
            }

            // What could not be measured is said before any number.
            string scanned = Path.Combine(folder, "in", "scan");
            Check(SynthCli("data", "synth", input, "-o", scanned + ".jsonl", "--fonts", fonts, "--format", "pdf", "--layout", "plain", "--scan", "none", "-n", "1").Code == 0, "scans written");
            var gap = SynthCli("data", "measure", scanned);
            Check(gap.Code == 0 && gap.Out.StartsWith("fonts not known on 4 of 4 pages (100%): a scan names no fonts", StringComparison.Ordinal), $"the gap first: {gap.Out}");

            var listed = SynthCli("data", "measure", "--list");
            Check(listed.Code == 0 && PageMeasures.Names.All(n => listed.Out.Contains(n + ": ", StringComparison.Ordinal)) && listed.Out.Contains("fonts.grey", StringComparison.Ordinal) && listed.Out.Contains("family", StringComparison.Ordinal), $"--list: {listed.Out}");
            Check(JsonNode.Parse(SynthCli("data", "measure", "--list", "-j").Out)!["measures"]!.AsArray().Count == PageMeasures.Names.Count, "--list as JSON");
            var arabic = SynthCli("data", "measure", documents, "--lang", "ar");
            Check(arabic.Code == 0 && arabic.Out.Contains("\u0627\u0644\u0635\u0641\u062D\u0627\u062A", StringComparison.Ordinal), $"in Arabic: {arabic.Out}");
            foreach (var (args, why) in new (string[], string)[]
            {
                ([], "Give the pages to measure"), ([Path.Combine(folder, "gone")], "gone"), ([documents, "--measures", "no-such"], "no-such"), ([documents, "--set", "fonts.size=1"], "size"), ([documents, "--set", "grey=1"], "MEASURE.KEY=VALUE"),
                ([documents, "--image-share", "2"], "share"), ([documents, "--sample", "-1"], "0 (all of them)"), ([Path.Combine(documents, "damaged.pdf")], "damaged.pdf"), ([input], "letters.txt"),
            })
            {
                var refused = SynthCli(["data", "measure", .. args]);
                Check(refused.Code == 2 && refused.Err.Contains(why, StringComparison.Ordinal), $"measure {string.Join(' ', args)}: exit {refused.Code}: {refused.Out} {refused.Err}");
            }
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }
}
