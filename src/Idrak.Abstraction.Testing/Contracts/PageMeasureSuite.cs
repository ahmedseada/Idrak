// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;
using System.Text.Json.Nodes;
using Idrak.Abstraction.Data;

namespace Idrak.Abstraction.Testing;

/// <summary>
/// The checks of a page measure (<see cref="IPageMeasure"/>, registered in <see cref="PageMeasures"/>) on pages of its own
/// choosing:
/// <list type="bullet">
/// <item>its columns are always the same, each named once, and its weights count something named;</item>
/// <item>a page gives rows of those columns, or says why it is unknown;</item>
/// <item>the same page gives the same rows, again and from several threads at once;</item>
/// <item>a blank page and an image without a mark on it are measured without failing;</item>
/// <item>none of its words is text of the page: a statistics file is given away, the page is not;</item>
/// <item>its rows go through a statistics file and back unchanged, to the digits the file keeps;</item>
/// <item>the settings it writes for a page drawn like the measured one are the same for the same seed;</item>
/// <item>an option it does not take is refused, naming it.</item>
/// </list>
/// </summary>
public sealed class PageMeasureSuite : ContractSuite<IPageMeasure>
{
    /// <summary>The option no page measure takes, which each must refuse naming it.</summary>
    public const string UnknownOption = "page-measure-suite-unknown-option";

    // A word of the page shorter than this may be a measure's own word too ("a", "of").
    private const int LeastWord = 4;

    private readonly IReadOnlyList<(string Name, Func<MeasuredPage> Page)> _pages;
    private readonly IReadOnlyDictionary<string, string> _options;

    /// <summary>The checks on <paramref name="pages"/>.</summary>
    /// <param name="pages">
    /// Pages, each made anew when asked, with a name for reports (at least one). Their text holds none of the measure's own
    /// words (a colour's name), which would be taken for the page's.
    /// </param>
    /// <param name="options">The options the measure is read with (its own keys); null for its defaults.</param>
    /// <exception cref="ArgumentException">No page.</exception>
    public PageMeasureSuite(IReadOnlyList<(string Name, Func<MeasuredPage> Page)> pages, IReadOnlyDictionary<string, string>? options = null)
    {
        ArgumentNullException.ThrowIfNull(pages);
        _pages = pages.Count > 0 ? [.. pages, ("a blank page", Blank), ("an image without a mark", White)] : throw new ArgumentException("A page measure is checked on pages: give at least one.", nameof(pages));
        _options = options ?? PageOptions.None;
    }

    /// <inheritdoc />
    public override string Name => "page-measure";

    /// <inheritdoc />
    public override IEnumerable<ContractCase> FixedCases() => _pages.Select((p, i) => new ContractCase(p.Name, new JsonObject { ["page"] = i, ["seed"] = 1 }));

    /// <inheritdoc />
    public override ContractCase RandomCase(Random random, bool large)
    {
        ArgumentNullException.ThrowIfNull(random);
        int page = random.Next(_pages.Count);
        return new ContractCase(_pages[page].Name, new JsonObject { ["page"] = page, ["seed"] = random.Next(1, int.MaxValue) });
    }

    /// <inheritdoc />
    public override void Run(IPageMeasure implementation, ContractCase @case, CaseChecks checks)
    {
        ArgumentNullException.ThrowIfNull(implementation);
        ArgumentNullException.ThrowIfNull(@case);
        ArgumentNullException.ThrowIfNull(checks);
        var make = _pages[(int)@case.Data["page"]!].Page;
        int seed = (int)@case.Data["seed"]!;
        checks.Check("columns", implementation.Columns.Count > 0 && implementation.Columns.Select(c => c.Name).Distinct(StringComparer.Ordinal).Count() == implementation.Columns.Count
            && implementation.Columns.SequenceEqual(implementation.Columns), "it has at least one column, no two of one name, and always the same ones");
        checks.Check("weights", !string.IsNullOrWhiteSpace(implementation.Of), "it says what its weights count (Of)");
        CheckRefusal(implementation, checks);

        var settings = implementation.Read(_options);
        MeasuredRows Measured(MeasuredPage page)
        {
            var made = new MeasuredRows(implementation.Columns);
            implementation.Measure(page, settings, made);
            return made;
        }

        var page = make();
        var rows = Measured(page);
        string said = rows.ToString();
        checks.Compare("again", Comparisons.Exact(said, Measured(page).ToString()));
        checks.Compare("a page made again", Comparisons.Exact(said, Measured(make()).ToString()));
        var others = new string[4];
        Parallel.For(0, others.Length, i => others[i] = Measured(page).ToString());
        checks.Compare("from several threads", Comparisons.Exact(string.Join("\n", Enumerable.Repeat(said, others.Length)), string.Join("\n", others)));
        checks.Compare("no text of the page", Leaked(page, rows));

        var builder = new PageStatisticsBuilder([implementation], new PageStatisticsOptions { SampleRows = int.MaxValue });
        builder.Add(0, [rows]);
        using var file = new MemoryStream();
        builder.Build().Write(file);
        var back = PageStatistics.Read(file.ToArray(), "the suite's file");
        checks.Compare("through a statistics file", Comparisons.Exact(Rounded(rows), Rounded(back.Samples[0].Of(implementation.Name)!)));

        checks.Compare("the settings of a page like it", Comparisons.Exact(Settings(implementation, rows, seed), Settings(implementation, rows, seed)));
    }

    private static void CheckRefusal(IPageMeasure measure, CaseChecks checks)
    {
        try
        {
            _ = measure.Read(new Dictionary<string, string> { [UnknownOption] = "1" });
            checks.Fail("an option it does not take", $"it took {UnknownOption}");
        }
        catch (ArgumentException e)
        {
            checks.Check("an option it does not take", e.Message.Contains(UnknownOption, StringComparison.Ordinal), $"the refusal does not name {UnknownOption}: {e.Message}");
        }
    }

    // The settings a measure writes, as text.
    private static string Settings(IPageMeasure measure, MeasuredRows rows, int seed)
    {
        var like = new PageLikeness(new PageSample(1, [KeyValuePair.Create(measure.Name, rows)]), new Random(seed), 150f / 72f);
        measure.Set(rows, like);
        return string.Join("; ", like.PageSettings.Select(p => $"{p.Key}={p.Value}").Concat(like.ScanSteps).Concat(like.ShapeSteps).Concat(like.Fonts.Select(f => f.ToString())).Append(like.Layout ?? "").Append($"{like.Grey}"));
    }

    // A word of the rows (or of a reason) that is a word of the page's text.
    private static string? Leaked(MeasuredPage page, MeasuredRows rows)
    {
        if (page.Content is not { } content)
        {
            return null;
        }

        var words = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var run in content.Runs)
        {
            foreach (string word in run.Text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries))
            {
                if (word.Length >= LeastWord)
                {
                    words.Add(word);
                }
            }
        }

        for (int r = 0; r < rows.Count; r++)
        {
            for (int c = 0; c < rows.Columns.Count; c++)
            {
                if (rows[r, c] is { IsWord: true } value && words.Contains(value.Word))
                {
                    return $"the column {rows.Columns[c].Name} holds \"{value.Word}\", a word of the page's text";
                }
            }
        }

        return null;
    }

    // The rows with numbers to the seven digits a file keeps.
    private static string Rounded(MeasuredRows rows)
    {
        var text = new StringBuilder(rows.Why ?? "");
        for (int r = 0; r < rows.Count; r++)
        {
            text.Append(CultureInfo.InvariantCulture, $"\n{rows.Weight(r):G7}");
            for (int c = 0; c < rows.Columns.Count; c++)
            {
                text.Append('|').Append(rows[r, c] is { IsNumber: true } value ? value.Number.ToString("G7", CultureInfo.InvariantCulture) : rows[r, c].ToString());
            }
        }

        return text.ToString();
    }

    private static MeasuredPage Blank() => new(MeasuredPageSource.Blank, new DocumentPage(0, 595, 842), () => Paper(1240, 1754)) { PixelsPerPoint = 150f / 72f };

    private static MeasuredPage White() => new(MeasuredPageSource.Image, null, () => Paper(620, 877)) { Stored = new StoredPageImage(DocumentImage.Raw, 620, 877, () => default) };

    private static ImageData Paper(int width, int height)
    {
        var pixels = new float[width * height];
        Array.Fill(pixels, 1f);
        return new ImageData(pixels, 1, height, width);
    }
}
