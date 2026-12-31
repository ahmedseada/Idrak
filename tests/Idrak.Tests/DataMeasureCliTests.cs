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
        ("data measure: --compare says how much is not alike, the worst first, and what was left out; data synth --like draws pages like the measured ones, says which fonts it has not, and what is given by hand wins (text, JSON, Arabic)", DataLikeCommandRuns),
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

    // A measure of effects of which it knows one on every other page, and another never.
    private sealed class LookToy : IPageMeasure
    {
        private int _pages;

        public string Name => "toy-look";

        public string Summary => "a toy";

        public string Of => "pages";

        public PageMeasureReads Reads => PageMeasureReads.Content;

        public IReadOnlySet<string> Keys { get; } = new OptionKeys();

        public IReadOnlyList<string> Sets { get; } = ["--scan noise"];

        public IReadOnlyList<MeasuredColumn> Columns { get; } = [MeasuredColumn.Number("noise", "levels", 1, "grain"), MeasuredColumn.Word("others", "effects never told")];

        public PageMeasureSettings Read(IReadOnlyDictionary<string, string> options) => new(options);

        public void Measure(MeasuredPage page, PageMeasureSettings settings, MeasuredRows rows) =>
            rows.Add(1, Interlocked.Increment(ref _pages) % 2 == 0 ? 7 : MeasuredValue.Unknown("too little blank paper"), MeasuredValue.Unknown("no pixel tells tape or stains"));

        public void Set(MeasuredRows rows, PageLikeness page)
        {
            if (rows.Value(0, "noise") is { IsNumber: true } noise)
            {
                page.Scan($"noise={noise.Number}");
            }
        }
    }

    private static void DataLikeCommandRuns(Device device)
    {
        CpuOnly(device);
        string folder = SyntheticFolder("measure-like");
        try
        {
            string input = MeasuredLetters(folder, 12), both = Path.Combine(folder, "both"), one = Path.Combine(folder, "one"), stats = Path.Combine(folder, "real.json");
            Directory.CreateDirectory(both);
            Directory.CreateDirectory(one);
            File.Copy(FontData("dejavu-sans-subset.ttf"), Path.Combine(one, "dejavu.ttf"));
            File.Copy(FontData("dejavu-sans-subset.ttf"), Path.Combine(both, "dejavu.ttf"));
            File.Copy(FontData("extension/source-sans-3.ttf"), Path.Combine(both, "source.ttf"));
            (int Code, string Out, string Err) Synth(string name, string fonts, params string[] more) =>
                SynthCli(["data", "synth", input, "-o", Path.Combine(folder, name + ".jsonl"), "--fonts", fonts, "-n", "3", "--seed", "4", .. more]);

            // The pages to be like: a narrow page, small text, wide margins, wide lines.
            string[] vector = ["--format", "pdf-vector", "--layout", "plain"];
            Check(Synth("real", both, [.. vector, "--page", "width=800,height=1200,size=19..21,margin=0.18,spacing=1.6"]).Code == 0 && SynthCli("data", "measure", Path.Combine(folder, "real"), "-o", stats).Code == 0, "the pages to be like");
            double Differs(string name) => (double)JsonNode.Parse(SynthCli("data", "measure", Path.Combine(folder, name), "--compare", stats, "-j").Out)!["overall"]!;
            var like = Synth("like", both, [.. vector, "--like", stats]);
            Check(like.Code == 0 && like.Out.Contains("pages like those of real.json: 36 kept whole, for 36 measured", StringComparison.Ordinal) && !like.Out.Contains("fonts named that are not in", StringComparison.Ordinal), $"--like: exit {like.Code}: {like.Out} {like.Err}");
            Check(Synth("plain", both, vector).Code == 0, "pages as without --like");
            double alike = Differs("like"), unlike = Differs("plain");
            Check(alike < 0.12 && unlike > 2 * alike, $"drawn like them {alike:F3} is not alike, drawn without {unlike:F3}");

            // Text that runs on: as many pages as it fills, each time it is gone through; what the pages have not is said.
            var running = Synth("flow", both, "--format", "pdf-vector", "--like", stats, "-j");
            var flowed = JsonNode.Parse(running.Out)!;
            Check(running.Code == 0 && (bool)flowed["like"]!["flowed"]! && flowed["like"]!["leftOut"]!.AsArray().Count == 0 && (int)flowed["records"]! == 12, $"--flow auto: {running.Out} {running.Err}");
            string Said(string file) => string.Join(" ", File.ReadLines(Path.Combine(folder, file + ".jsonl")).Select(l => (string)JsonNode.Parse(l)!["conversations"]![1]!["value"]!));
            string[] all = File.ReadAllText(input).Replace("---", " ", StringComparison.Ordinal).Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
            Check(Said("flow").Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries).SequenceEqual([.. all, .. all, .. all]), "all of the text three times (-n 3)");
            Check((int)JsonNode.Parse(Synth("off", both, "--format", "pdf-vector", "--like", stats, "--flow", "off", "-j").Out)!["pages"]! == 36, "--flow off");
            string few = Path.Combine(folder, "few.json");
            Check(SynthCli("data", "measure", Path.Combine(folder, "real"), "--measures", "page,fonts,layout", "-o", few).Code == 0
                  && Synth("few", both, "--format", "pdf-vector", "--like", few).Out.Contains("no shapes in few.json", StringComparison.Ordinal), "a file without shapes: said");

            // A font the pages name that is not at hand: said, with how much of the text it touches; a setting given by hand wins.
            var fewer = Synth("fewer", one, [.. vector, "--like", stats, "--page", "size=30", "-j"]);
            var said = JsonNode.Parse(fewer.Out)!["like"]!;
            Check(fewer.Code == 0 && said["standIns"]!.AsArray() is [{ } only] && ((string)only!["family"]!).StartsWith("SourceSans", StringComparison.Ordinal) && (double)only["share"]! is > 0.2 and < 0.8 && said["missing"]!.AsArray().Count == 0, $"a font that is not at hand: {fewer.Out} {fewer.Err}");
            var told = Synth("told", one, [.. vector, "--like", stats]);
            Check(told.Out.Contains("each drawn in the one most like it", StringComparison.Ordinal) && told.Out.Contains(": DejaVu Sans", StringComparison.Ordinal), $"said in words: {told.Out}");
            var sizes = JsonNode.Parse(SynthCli("data", "measure", Path.Combine(folder, "fewer"), "--measures", "fonts,layout", "-j").Out)!["measures"]!;
            Check(Math.Abs((double)sizes["fonts"]!["columns"]!["size"]!["least"]! - 14.4) < 0.1 && Math.Abs((double)sizes["fonts"]!["columns"]!["size"]!["most"]! - 14.4) < 0.1 && Math.Abs((double)sizes["layout"]!["columns"]!["left"]!["median"]! - 0.18) < 0.02,
                $"the size given by hand, the margin of the pages: {sizes["fonts"]!["columns"]!["size"]!.ToJsonString()} {sizes["layout"]!["columns"]!["left"]!.ToJsonString()}");

            // What was not told of the measured pages is not drawn, and said once: how many pages, and why.
            PageMeasures.Register(new LookToy());
            try
            {
                string looks = Path.Combine(folder, "looks.json");
                Check(SynthCli("data", "measure", Path.Combine(folder, "real"), "-o", looks).Code == 0, "looks measured");
                var scans = Synth("looked", both, "--format", "pdf", "--layout", "plain", "--like", looks, "-j");
                var untold = JsonNode.Parse(scans.Out)!["like"]!["untold"]!.AsArray().ToDictionary(u => (string)u!["column"]!, u => (Why: (string)u!["why"]!, Share: (double)u["share"]!));
                var drawnLooks = File.ReadLines(Path.Combine(folder, "looked.manifest.jsonl")).Select(l => (string?)JsonNode.Parse(l)!["scan"] ?? "").ToList();
                Check(untold.Count == 2 && untold["others"] == ("no pixel tells tape or stains", 1.0) && untold["noise"] is { Why: "too little blank paper", Share: > 0.2 and < 0.8 } noise
                      && drawnLooks.Count(l => l.Length == 0) == (int)Math.Round(noise.Share * drawnLooks.Count) && drawnLooks.Where(l => l.Length > 0).All(l => l.Contains("noise=7", StringComparison.Ordinal)), $"what is not told: {scans.Out} {scans.Err}; {string.Join(" | ", drawnLooks.Distinct())}");
                var words = Synth("looked", both, "--format", "pdf", "--layout", "plain", "--like", looks).Out;
                Check(words.Split("not told from the measured pages").Length == 2 && words.Contains("100%  toy-look (others): no pixel tells tape or stains", StringComparison.Ordinal) && words.Contains("toy-look (noise): too little blank paper", StringComparison.Ordinal), $"said once: {words}");
                Check(!Synth("looked", both, "--format", "pdf", "--layout", "plain", "--like", looks, "--scan", "none").Out.Contains("not told", StringComparison.Ordinal), "a look given by hand");
            }
            finally
            {
                PageMeasures.Unregister("toy-look");
            }

            // The comparison in words: a table with one number a measure, the worst columns, one number over all; what was left out.
            File.WriteAllText(Path.Combine(folder, "plain", "damaged.pdf"), "%PDF-1.4\nnothing");
            string plain = Path.Combine(folder, "plain.json");
            var (code, output, error) = SynthCli("data", "measure", Path.Combine(folder, "plain"), "--compare", stats, "--worst", "3", "-o", plain);
            var lines = output.Split('\n').Select(l => l.TrimEnd()).ToList();
            int worst = lines.IndexOf("The most different:");
            Check(code == 0 && File.Exists(plain) && output.Contains("How much of these pages is not like those of real.json:", StringComparison.Ordinal) && lines.Any(l => l.StartsWith("over all: ", StringComparison.Ordinal) && l.Contains("% not alike", StringComparison.Ordinal))
                  && worst > 0 && lines.Skip(worst + 1).TakeWhile(l => l.Length > 0).Count() == 3 && output.Contains("left out: a damaged file (1)", StringComparison.Ordinal) && output.Contains("damaged.pdf", StringComparison.Ordinal)
                  && PageMeasures.Names.Where(n => n != "letters" && PageMeasures.Get(n) is var measure && measure.Runs(measure.Read(PageOptions.None))).All(n => lines.Any(l => l.StartsWith(n, StringComparison.Ordinal))), $"--compare: exit {code}: {output} {error}");
            var numbers = lines.Skip(worst + 1).Take(3).Select(l => int.Parse(l.Trim().Split('%')[0], System.Globalization.CultureInfo.InvariantCulture)).ToList();
            Check(numbers.SequenceEqual(numbers.OrderDescending()), $"the worst first: {string.Join(", ", numbers)}");

            // Two files, nothing measured again: the same number; the same file differs by nothing; a wide tolerance forgives.
            double Between(params string[] args) => (double)JsonNode.Parse(SynthCli(["data", "measure", .. args, "-j"]).Out)!["overall"]!;
            Check(Between(plain, "--compare", stats) == unlike && Between(stats, "--compare", stats) == 0 && Between(plain, "--compare", stats, "--tolerance", "20") < unlike, "two files");
            var arabic = SynthCli("data", "measure", plain, "--compare", stats, "--lang", "ar");
            Check(arabic.Code == 0 && !arabic.Out.Contains("over all", StringComparison.Ordinal) && !arabic.Out.Contains("not alike", StringComparison.Ordinal) && !arabic.Out.Contains(" here, ", StringComparison.Ordinal), $"in Arabic: {arabic.Out}");
            var likeArabic = Synth("ar", one, [.. vector, "--like", stats, "--lang", "ar"]);
            Check(likeArabic.Code == 0 && !likeArabic.Out.Contains("pages like those", StringComparison.Ordinal) && !likeArabic.Out.Contains("fonts named", StringComparison.Ordinal), $"--like in Arabic: {likeArabic.Out}");

            // The fonts scans look most like, among those given.
            Check(Synth("scans", both, "--format", "pdf", "--layout", "plain", "--scan", "none", "--page", "size=38..40").Code == 0, "scans written");
            var named = JsonNode.Parse(SynthCli("data", "measure", Path.Combine(folder, "scans"), "--fonts", both, "--measures", "letters", "-j").Out)!["measures"]!["letters"]!["columns"]!;
            Check(named["font"]!["words"]!.AsObject().Select(w => w.Key).Order(StringComparer.Ordinal).ToList() is ["DejaVuSans", { } sans] && sans.StartsWith("SourceSans", StringComparison.Ordinal) && (double)named["sure"]!["median"]! > 0.5, $"--fonts: {named["font"]!.ToJsonString()} {named["sure"]!.ToJsonString()}");

            // The resolution of the pages, up to the most asked.
            Check(Synth("coarse", both, [.. vector[2..], "--format", "pdf", "--scan", "none", "--like", Statistics("scans"), "--like-dpi", "100"]).Code == 0
                  && (double)JsonNode.Parse(SynthCli("data", "measure", Path.Combine(folder, "coarse"), "--measures", "page", "-j").Out)!["measures"]!["page"]!["columns"]!["dpi"]!["most"]! is > 99 and < 101, "--like-dpi");
            string Statistics(string name)
            {
                Check(SynthCli("data", "measure", Path.Combine(folder, name), "-o", Path.Combine(folder, name + ".stats.json")).Code == 0, $"{name} measured");
                return Path.Combine(folder, name + ".stats.json");
            }

            foreach (var (args, why) in new (string[], string)[]
            {
                (["data", "measure", plain, "--compare", Path.Combine(folder, "gone.json")], "gone.json"), (["data", "measure", plain, "--compare", input], "letters.txt"), (["data", "measure", plain, "--compare", stats, "--worst", "-1"], "0 or more"),
                (["data", "measure", plain, "--compare", stats, "--tolerance", "x"], "--tolerance"), (["data", "measure", Path.Combine(folder, "real"), "--fonts", Path.Combine(folder, "gone")], "gone"),
                (["data", "synth", input, "-o", Path.Combine(folder, "no.jsonl"), "--fonts", both, "--like", Path.Combine(folder, "gone.json")], "gone.json"), (["data", "synth", input, "-o", Path.Combine(folder, "no.jsonl"), "--fonts", both, "--like", input], "letters.txt"),
                (["data", "synth", input, "-o", Path.Combine(folder, "no.jsonl"), "--fonts", both, "--like-dpi", "200"], "--like"), (["data", "synth", input, "-o", Path.Combine(folder, "no.jsonl"), "--fonts", both, "--flow", "lines"], "--like"),
                (["data", "synth", input, "-o", Path.Combine(folder, "no.jsonl"), "--fonts", both, "--like", stats, "--flow", "wide"], "wide"),
            })
            {
                var refused = SynthCli(args);
                Check(refused.Code == 2 && refused.Err.Contains(why, StringComparison.Ordinal), $"{string.Join(' ', args)}: exit {refused.Code}: {refused.Out} {refused.Err}");
            }
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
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
