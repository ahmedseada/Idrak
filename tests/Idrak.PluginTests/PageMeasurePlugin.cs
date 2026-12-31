// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Abstraction.Testing;
using Idrak.Imaging;

namespace Idrak.PluginTests;

/// <summary>
/// A page measure of one's own, written on Idrak's public API alone: how much of a page is dark, one row a page, read from
/// its pixels, and the ink it sets on a page drawn like it.
/// </summary>
/// <param name="name">The name it registers under.</param>
/// <param name="behaviour">How it misbehaves (the guards' proof): it fails, or it says half as much.</param>
public sealed class ToyPageMeasure(string name = ToyPageMeasure.DefaultName, ToyBehaviour behaviour = ToyBehaviour.Plain) : IPageMeasure
{
    /// <summary>The toy's name.</summary>
    public const string DefaultName = "outside-dark";

    /// <summary>The option that sets the level under which a pixel is dark, 0 to 255 (128 unless set).</summary>
    public const string LevelKey = "level";

    private sealed class Settings(IReadOnlyDictionary<string, string> options, int level) : PageMeasureSettings(options)
    {
        public int Level => level;
    }

    /// <inheritdoc />
    public string Name { get; } = name;

    /// <inheritdoc />
    public string Summary => "how much of a page is dark (the outside proof's measure)";

    /// <inheritdoc />
    public string Of => "pages";

    /// <inheritdoc />
    public PageMeasureReads Reads => PageMeasureReads.Pixels;

    /// <inheritdoc />
    public IReadOnlySet<string> Keys { get; } = new OptionKeys(LevelKey);

    /// <inheritdoc />
    public IReadOnlyList<string> Sets { get; } = ["--page ink"];

    /// <inheritdoc />
    public IReadOnlyList<MeasuredColumn> Columns { get; } =
    [
        MeasuredColumn.Number("dark", "share", 0.01, "the share of the page's pixels that are dark"),
        MeasuredColumn.Word("amount", "little, some or much of it", splits: true),
    ];

    /// <inheritdoc />
    public PageMeasureSettings Read(IReadOnlyDictionary<string, string> options)
    {
        ArgumentNullException.ThrowIfNull(options);
        int level = 128;
        foreach (var (key, value) in options)
        {
            if (!key.Equals(LevelKey, StringComparison.OrdinalIgnoreCase) || !int.TryParse(value, NumberStyles.Integer, CultureInfo.InvariantCulture, out level) || level is < 0 or > 255)
            {
                throw new ArgumentException($"The measure {Name} takes {LevelKey} from 0 to 255, not {key}={value}.", nameof(options));
            }
        }

        return new Settings(options, level);
    }

    /// <inheritdoc />
    public void Measure(MeasuredPage page, PageMeasureSettings settings, MeasuredRows rows)
    {
        ArgumentNullException.ThrowIfNull(page);
        ArgumentNullException.ThrowIfNull(rows);
        if (behaviour == ToyBehaviour.Fails)
        {
            throw new InvalidOperationException("the toy measure fails");
        }

        int level = ((Settings)settings).Level;
        long dark = 0;
        foreach (byte pixel in page.Grey.Span)
        {
            dark += pixel < level ? 1 : 0;
        }

        double share = (double)dark / page.Grey.Length * (behaviour == ToyBehaviour.Differs ? 0.5 : 1);
        rows.Add(1, share, share < 0.1 ? "little" : share < 0.5 ? "some" : "much");
    }

    /// <inheritdoc />
    public void Set(MeasuredRows rows, PageLikeness page)
    {
        ArgumentNullException.ThrowIfNull(rows);
        ArgumentNullException.ThrowIfNull(page);
        if (rows.Count > 0)
        {
            page.Page("ink", Math.Clamp(rows.Value(0, "dark").Or(0.5) + 0.5, 0, 1));
        }
    }
}

/// <summary>The proof that a page measure outside Idrak plugs into the runs, the statistics and the guards.</summary>
internal static class PageMeasurePluginTests
{
    private const string ProofName = "outside-dark-proof";

    private static readonly Lock Gate = new();
    private static bool s_defaults;

    public static void RegistersAndConforms(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;
        }

        var measure = new ToyPageMeasure();
        PageMeasures.Register(measure);
        try
        {
            Check(ReferenceEquals(PageMeasures.Get("OUTSIDE-DARK"), measure) && PageMeasures.Names.Contains(ToyPageMeasure.DefaultName), "found by name in any case");
            Conformance.CheckPageMeasure(measure, [("a page a quarter dark", () => PageMeasurer.Page(Page(0.25f))), ("a page nearly black", () => PageMeasurer.Page(Page(0.9f)))]).ThrowIfFailed();

            // Run with the library's over a folder of images, its settings by its name, and drawn from.
            string folder = Path.Combine(Path.GetTempPath(), $"idrak-outside-measure-{Guid.NewGuid():N}");
            Directory.CreateDirectory(folder);
            try
            {
                for (int i = 0; i < 4; i++)
                {
                    File.WriteAllBytes(Path.Combine(folder, $"{i}.png"), ImageEncoders.Get("png").Encode(Page(i < 3 ? 0.25f : 0.9f)));
                }

                var statistics = PageMeasurer.Measure([folder], new PageMeasurerOptions { Settings = PageMeasures.ParseSettings($"{ToyPageMeasure.DefaultName}.{ToyPageMeasure.LevelKey}=200") }).Statistics;
                var dark = statistics.Measure(ToyPageMeasure.DefaultName)!;
                Check(statistics.Measure(PageMeasures.Page) is { Pages: 4 } && dark.Column("dark")!.Bins is [{ Weight: 3 }, { Weight: 1 }] && dark.Column("amount")!.Share("some") == 0.75 && statistics.Groups == 2, "measured beside the library's, its words telling kinds of pages apart");
                var like = new PageLikeness(statistics.Samples.First(s => s.Of(ToyPageMeasure.DefaultName)!.Value(0, "amount") == "much"), new Random(1), 2f);
                measure.Set(like.Sample.Of(ToyPageMeasure.DefaultName)!, like);
                Check(like.PageSettings is [{ Key: "ink", Value: "1" }], $"the settings of a page like it: {string.Join(", ", like.PageSettings)}");
            }
            finally
            {
                Directory.Delete(folder, recursive: true);
            }
        }
        finally
        {
            Check(PageMeasures.Unregister(ToyPageMeasure.DefaultName) && PageMeasures.Find(ToyPageMeasure.DefaultName) is null, "unregistered");
        }

        try
        {
            PageMeasures.Get(ToyPageMeasure.DefaultName);
            Check(false, "an unregistered name was found");
        }
        catch (NotRegisteredException e)
        {
            Check(e.Registry == nameof(PageMeasures) && e.Message.Contains("PageMeasures.Register", StringComparison.Ordinal), $"the refusal: {e.Message}");
        }
    }

    public static void OverridesFallsBackAndShadows(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;
        }

        lock (Gate)
        {
            if (!s_defaults)
            {
                // A library default stays for the process: the stand-in for a measure the library ships.
                Overrides.AsLibraryDefaults(() => PageMeasures.Register(new ToyPageMeasure(ProofName)));
                s_defaults = true;
            }
        }

        double Measured() => PageMeasurer.Measure(PageMeasurer.Page(Page(0.25f)), ProofName).Value(0, "dark").Number;
        try
        {
            PageMeasures.Register(new ToyPageMeasure(ProofName, ToyBehaviour.Fails));
            Check(PageMeasures.Origin(ProofName) == typeof(PageMeasurePluginTests).Assembly.GetName().Name && PageMeasures.Default(ProofName) is not null, "the app's measure over the library's");
            try
            {
                Measured();
                Check(false, "the app's measure's failure was not reported");
            }
            catch (InvalidOperationException)
            {
                // Throw, the default policy: the app's failure reaches the caller.
            }

            PageMeasures.SetPolicy(ProofName, SlotPolicy.FallBack);
            Check(Math.Abs(Measured() - 0.25) < 0.01, "under FallBack the library's measure answers the failing call");
            Check(Row() is { Failures: >= 2, FallBacks: >= 1 }, $"the report: {Row()}");
            PageMeasures.Register(new ToyPageMeasure(ProofName, ToyBehaviour.Differs));
            PageMeasures.SetPolicy(ProofName, SlotPolicy.Shadow, shadowRate: 1);
            Check(Math.Abs(Measured() - 0.25) < 0.01, "under Shadow the library's measure answers");
            Check(Row() is { Compared: >= 1, Differed: >= 1 }, $"the comparison: {Row()}");
        }
        finally
        {
            PageMeasures.Unregister(ProofName);
            PageMeasures.SetPolicy(ProofName, SlotPolicy.Throw);
        }

        Check(PageMeasures.Origin(ProofName) == Overrides.Library, "unregistered, the library's is back");
    }

    private static SlotOverride? Row() => Overrides.Report().FirstOrDefault(o => o.Registry == nameof(PageMeasures) && o.Name == ProofName);

    // A page whose first rows are black, a share of it.
    private static ImageData Page(float dark)
    {
        const int Width = 40, Height = 60;
        var pixels = new float[Width * Height];
        Array.Fill(pixels, 1f, (int)(dark * pixels.Length), pixels.Length - (int)(dark * pixels.Length));
        return new ImageData(pixels, 1, Height, Width);
    }

    private static void Check(bool condition, string message)
    {
        if (!condition)
        {
            throw new InvalidOperationException(message);
        }
    }
}
