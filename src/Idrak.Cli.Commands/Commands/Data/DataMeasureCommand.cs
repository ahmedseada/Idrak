// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text.Json.Nodes;
using Idrak.Cli.Shared;
using Idrak.Imaging;

namespace Idrak.Cli.Commands.Data;

/// <summary>
/// <c>idrak data measure INPUT... -o STATS.json</c>: what a set of pages is like (<see cref="PageMeasurer"/>): every
/// registered measure (<see cref="PageMeasures"/>) of every page of images, documents and folders of them, as a summary and
/// as a statistics file (<see cref="PageStatistics"/>).
/// </summary>
internal sealed class DataMeasureCommand : Command
{
    public override string Name => "data measure";

    public override string Summary => "Statistics of real pages (PDFs, images, folders of them): fonts, sizes, colours, page sizes";

    public override string Usage => $$"""
        INPUT... [-o STATS.json] [options]

        Measures every page of the inputs: documents ({{string.Join(", ", DocumentFormats.Extensions)}}), images ({{string.Join(", ", ImageCodecs.Extensions)}})
        and folders of them with all their folders. Shows what the pages are like and writes it as one JSON file: for each
        measure the distribution of what it found over all pages, and a number of the pages kept whole, so that what belongs
        together on a page stays together (each kept page says how many pages it stands for; every kind of page keeps at
        least one, so a rare kind stays).

        What cannot be measured is said to be unknown, with how many pages and why (an image names no fonts); nothing is
        guessed or filled in. A file or page that cannot be read is left out, counted and named here.

        The file holds numbers and font names only: no text, no picture, and no file's name or path unless --name-files asks.

        Options:
          -o, --out FILE       write the statistics here (JSON)
              --measures M,..  the measures to run (every registered one); --list shows them
              --set SETTINGS   the measures' own settings, MEASURE.KEY=VALUE,... ({{PageMeasures.SettingsVariable}}),
                               such as fonts.grey=0.2: a colour weaker than this counts as none (0.12)
              --sample N       measure N pages, chosen from all of them by --seed (every page)
              --keep N         pages kept whole in the file (1000; 0: none)
              --image-share S  the share of a document's page an image covers for the page to be a scan (0.5)
              --image-cover S  how much of an image shows from which on it hides what is painted under it (0.5): a paler one
                               over a page (a watermark) leaves the page drawn, its fonts counted
              --detector M     a trained detector's model, for the measure areas: what it names on each page (a package that
                               registers that measure has to be there: refused where there is none)
              --dpi N          the resolution a page drawn by software is drawn at, for measures that read pixels
                               (IDRAK_DOCUMENT_DPI; 150)
              --most-dpi N     the highest resolution a scan of several images is drawn at (600)
              --workers N      pages measured at once (one per processor)
              --memory MB      the memory the pages' pixels may take together (half of what is free)
              --password PW    the password of encrypted documents
              --name-files     name the files measured in the statistics file
              --list           the measures: what each says, in which columns, and what of drawn pages it sets

        Shows its progress: files counted, then pages measured, how fast, and the time left.

        Examples:
          idrak data measure letters/ -o letters.json
          idrak data measure report.pdf
          idrak data measure scans/ newsletters/ photo.jpg -o all.json --sample 2000
          idrak data measure --list
        """;

    public override IReadOnlyCollection<string> ValueOptions { get; } =
        ["--out", "--measures", "--set", "--sample", "--keep", "--image-share", "--image-cover", "--detector", "--dpi", "--most-dpi", "--workers", "--memory", "--password"];

    public override IReadOnlyCollection<string> Flags { get; } = ["--name-files", "--list"];

    public override IReadOnlyDictionary<string, string> ShortForms { get; } = new Dictionary<string, string> { ["-o"] = "--out" };

    // The measure a detector's model is for.
    private const string Areas = "areas";

    // The words and the numbers a column's line names, at most.
    private const int MostWords = 6, MostNumbers = 3;

    public override int Run(CommandContext context)
    {
        if (context.Flag("--list"))
        {
            List(context);
            return ExitCodes.Ok;
        }

        if (context.Positional.Count == 0)
        {
            throw new UsageException(Messages.T("Give the pages to measure: PDFs, images or folders of them."));
        }

        if (context.Positional.FirstOrDefault(p => !File.Exists(p) && !Directory.Exists(p)) is { } missing)
        {
            throw new UsageException(Messages.T("{0} is not there.", missing));
        }

        PageMeasurerResult result;
        try
        {
            var options = Options(context);
            using var line = new ProgressLine(context, Messages.T("counting pages"), unit: ProgressUnit.Items);
            result = PageMeasurer.Measure(context.Positional, options, new Pages(line), context.TimeoutToken);
            line.Finish();
        }
        catch (Exception e) when (e is ArgumentException or InvalidDataException or NotSupportedException or IOException or UnauthorizedAccessException)
        {
            throw new UsageException(e.Message);
        }

        string? output = context.Option("--out");
        if (output is not null)
        {
            if (Path.GetDirectoryName(Path.GetFullPath(output)) is { Length: > 0 } folder)
            {
                Directory.CreateDirectory(folder);
            }

            result.Statistics.Write(output);
        }

        Show(context, result, output);
        return ExitCodes.Ok;
    }

    private static PageMeasurerOptions Options(CommandContext context)
    {
        var defaults = new PageMeasurerOptions();
        double Number(string option, double fallback) => context.Option(option) is not { } text ? fallback
            : double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out double value) ? value : throw new UsageException($"{option} takes a number, not '{text}'.");
        var settings = context.Options("--set") is { Count: > 0 } set ? PageMeasures.ParseSettings(string.Join(',', set)) : defaults.Settings;
        if (context.Option("--detector") is { } model)
        {
            // An option of its own beside --set: a path may hold what separates settings.
            if (PageMeasures.Find(Areas) is null)
            {
                throw new UsageException(Messages.T("--detector is for the page measure {0}, which is not registered here (registered: {1}); a package that registers it has to be loaded.", Areas, string.Join(", ", PageMeasures.Names)));
            }

            settings = With(settings, Areas, "model", model);
        }

        return defaults with
        {
            Measures = [.. context.Options("--measures").SelectMany(m => m.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))],
            Settings = settings,
            Pages = context.IntOption("--sample", 0),
            Workers = context.IntOption("--workers", 0),
            Password = context.Option("--password"),
            Dpi = (float)Number("--dpi", defaults.Dpi),
            MostDpi = (float)Number("--most-dpi", defaults.MostDpi),
            ImageShare = Number("--image-share", defaults.ImageShare),
            ImageCover = Number("--image-cover", defaults.ImageCover),
            MemoryBytes = context.IntOption("--memory", 0) * (1L << 20),
            NameFiles = context.Flag("--name-files"),
            Statistics = defaults.Statistics with { Samples = context.IntOption("--keep", defaults.Statistics.Samples), Seed = context.Seed ?? 0 },
        };
    }

    // The measures' settings with one more of `measure`.
    private static Dictionary<string, IReadOnlyDictionary<string, string>> With(IReadOnlyDictionary<string, IReadOnlyDictionary<string, string>> settings, string measure, string key, string value)
    {
        var own = new Dictionary<string, string>(settings.TryGetValue(measure, out var given) ? given : PageOptions.None, StringComparer.OrdinalIgnoreCase) { [key] = value };
        return new Dictionary<string, IReadOnlyDictionary<string, string>>(settings, StringComparer.OrdinalIgnoreCase) { [measure] = own };
    }

    // The library's progress on the progress line: the files counted, then the pages measured.
    private sealed class Pages(ProgressLine line) : IProgress<PageMeasurerProgress>
    {
        private readonly Lock _gate = new();
        private bool _measuring;

        public void Report(PageMeasurerProgress value)
        {
            lock (_gate)
            {
                if (!value.Counting && !_measuring)
                {
                    _measuring = true;
                    line.NextStage(Messages.T("measuring pages"), value.Total, ProgressUnit.Items);
                }

                if (value.Counting == !_measuring)
                {
                    line.Total = value.Total;
                    line.Report(value.Done);
                }
            }
        }
    }

    private static void List(CommandContext context)
    {
        var measures = PageMeasures.Names.Select(n => PageMeasures.Get(n)).ToList();
        foreach (var measure in measures)
        {
            context.Write($"{measure.Name}: {measure.Summary}");
            if (measure.Keys.Count > 0)
            {
                context.Write($"  {Messages.T("settings")}: {string.Join(", ", measure.Keys.Select(k => $"{measure.Name}.{k}"))}");
            }

            if (measure.Sets.Count > 0)
            {
                context.Write($"  {Messages.T("sets of drawn pages")}: {string.Join(", ", measure.Sets)}");
            }

            context.Table([Messages.T("Column"), Messages.T("Unit"), Messages.T("What it says")],
                measure.Columns.Select(c => (IReadOnlyList<string>)[c.Name, c.Kind == MeasuredValueKind.Word ? "-" : c.Unit.Length > 0 ? c.Unit : "1", c.Summary]));
        }

        context.WriteJson(new JsonObject
        {
            ["measures"] = new JsonArray([.. measures.Select(m => (JsonNode)new JsonObject
            {
                ["name"] = m.Name, ["summary"] = m.Summary, ["of"] = m.Of, ["settings"] = Texts(m.Keys), ["sets"] = Texts(m.Sets),
                ["columns"] = new JsonArray([.. m.Columns.Select(c => (JsonNode)new JsonObject
                {
                    ["name"] = c.Name, ["kind"] = c.Kind == MeasuredValueKind.Word ? "word" : "number", ["unit"] = c.Unit, ["summary"] = c.Summary,
                })]),
            })]),
        });
    }

    private static JsonArray Texts(IEnumerable<string> texts) => new([.. texts.Select(t => (JsonNode)t)]);

    private static string Count(double value) => value.ToString("#,0.##", CultureInfo.InvariantCulture);

    private static string Share(double part, double whole)
    {
        double share = whole > 0 ? 100 * part / whole : 0;
        return share is > 0 and < 1 ? "<1%" : string.Create(CultureInfo.InvariantCulture, $"{share:0}%");
    }

    private static void Show(CommandContext context, PageMeasurerResult result, string? output)
    {
        // What could not be measured comes first: a gap a reader should see before any number.
        var statistics = result.Statistics;
        foreach (var measure in statistics.Measures.Where(m => m.Unknown.Count > 0))
        {
            double pages = measure.Unknown.Sum(u => u.Weight);
            context.Write(Messages.T("{0} not known on {1} of {2} pages ({3}): {4}", measure.Name, Count(pages), Count(statistics.Pages), Share(pages, statistics.Pages),
                string.Join("; ", measure.Unknown.Select(u => measure.Unknown.Count == 1 ? u.Word : $"{u.Word} ({Count(u.Weight)})"))));
        }

        if (statistics.Measures.Any(m => m.Unknown.Count > 0))
        {
            context.Write("");
        }

        foreach (var measure in statistics.Measures)
        {
            context.Write($"{measure.Name}: {Messages.T("{0} pages, {1} {2}", Count(measure.Pages), Count(measure.Weight), measure.Of)}");
            if (measure.Weight > 0)
            {
                context.Table([Messages.T("Column"), Messages.T("What was found"), Messages.T("Not known")],
                    measure.Columns.Select(c => (IReadOnlyList<string>)[c.Column.Name, Found(c), NotKnown(c)]));
            }

            context.Write("");
        }

        foreach (var why in statistics.Skipped)
        {
            context.Write(Messages.T("left out: {0} ({1})", why.Word, Count(why.Weight)));
        }

        foreach (string skip in result.Skips.Take(10))
        {
            context.Write($"  {skip}");
        }

        context.Write(Messages.T("{0} pages of {1} in {2} files measured in {3} s; {4} kinds of pages, {5} pages kept whole", Count(statistics.Pages), Count(statistics.Found), Count(statistics.Files),
            result.Elapsed.TotalSeconds.ToString("0.0", CultureInfo.InvariantCulture), statistics.Groups, statistics.Samples.Count));
        if (output is not null)
        {
            context.Write(Messages.T("written to {0}", output));
        }

        context.WriteJson(new JsonObject
        {
            ["pages"] = statistics.Pages, ["found"] = statistics.Found, ["files"] = statistics.Files, ["kinds"] = statistics.Groups, ["kept"] = statistics.Samples.Count, ["output"] = output,
            ["seconds"] = Math.Round(result.Elapsed.TotalSeconds, 2),
            ["skipped"] = new JsonObject(statistics.Skipped.Select(s => KeyValuePair.Create(s.Word, (JsonNode?)s.Weight))), ["skips"] = Texts(result.Skips),
            ["measures"] = new JsonObject(statistics.Measures.Select(m => KeyValuePair.Create(m.Name, (JsonNode?)new JsonObject
            {
                ["pages"] = m.Pages, ["of"] = m.Of, ["weight"] = m.Weight, ["unknown"] = new JsonObject(m.Unknown.Select(u => KeyValuePair.Create(u.Word, (JsonNode?)u.Weight))),
                ["columns"] = new JsonObject(m.Columns.Select(c => KeyValuePair.Create(c.Column.Name, (JsonNode?)Json(c)))),
            }))),
        });
    }

    private static JsonObject Json(ColumnStatistics column)
    {
        var json = new JsonObject { ["known"] = column.Weight, ["unknown"] = new JsonObject(column.Unknown.Select(u => KeyValuePair.Create(u.Word, (JsonNode?)u.Weight))) };
        if (column.Column.Kind == MeasuredValueKind.Word)
        {
            json["words"] = new JsonObject(column.Words.Take(50).Select(w => KeyValuePair.Create(w.Word, (JsonNode?)w.Weight)));
            return json;
        }

        json["unit"] = column.Column.Unit;
        json["least"] = column.Least;
        json["low"] = column.Quantile(0.1);
        json["median"] = column.Quantile(0.5);
        json["high"] = column.Quantile(0.9);
        json["most"] = column.Most;
        json["mean"] = Math.Round(column.Mean, 4);
        json["deviation"] = Math.Round(column.Deviation, 4);
        return json;
    }

    // A column in a line: the words with their shares, or the middle number, where most lie and those met most often.
    private static string Found(ColumnStatistics column)
    {
        if (column.Weight <= 0)
        {
            return "-";
        }

        if (column.Column.Kind == MeasuredValueKind.Word)
        {
            string words = string.Join(", ", column.Words.Take(MostWords).Select(w => $"{w.Word} {Share(w.Weight, column.Weight)}"));
            int more = column.Words.Count - MostWords;
            return more > 0 || column.Others > 0 ? words + ", " + Messages.T("{0} more", more > 0 ? more : 1) : words;
        }

        string unit = column.Column.Unit is { Length: > 0 } u ? " " + u : "";
        string Shown(double value) => value.ToString("0.###", CultureInfo.InvariantCulture);
        if (column.Bins.Count == 1)
        {
            return $"{Shown(column.Bins[0].Value)}{unit}";
        }

        string often = string.Join(", ", column.Bins.OrderByDescending(b => b.Weight).ThenBy(b => b.Value).Take(MostNumbers).Select(b => $"{Shown(b.Value)} {Share(b.Weight, column.Weight)}"));
        return Messages.T("{0} in the middle, most {1} to {2}, all {3} to {4}: {5}", Shown(column.Quantile(0.5)) + unit, Shown(column.Quantile(0.1)), Shown(column.Quantile(0.9)),
            Shown(column.Least), Shown(column.Most), often);
    }

    private static string NotKnown(ColumnStatistics column) =>
        column.Unknown.Count == 0 ? "" : string.Join("; ", column.Unknown.Select(u => $"{Share(u.Weight, column.Total)}: {u.Word}"));
}
