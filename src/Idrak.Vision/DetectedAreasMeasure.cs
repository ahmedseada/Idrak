// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Vision.Abstractions;

namespace Idrak.Vision;

/// <summary>
/// "areas": the areas a trained detector names on a page, a row each: its class's name as the model gives it, its score, its
/// place and size. The detector is the user's own (the setting <c>model</c>: a model folder or file whose family is
/// registered in <see cref="ImageModelFamilies"/>); without one, every page is unknown, and nothing is looked at. It is
/// read once a run and sees one page at a time; what it names is what it was trained to name, never something the library
/// knows.
/// </summary>
internal sealed class DetectedAreasMeasure : IPageMeasure
{
    /// <summary>The columns' names.</summary>
    public const string Area = "area", Score = "score", X = "x", Y = "y", Width = "width", Height = "height";

    /// <summary>The keys of its settings.</summary>
    public const string ModelKey = "model", ScoreKey = "score", OverlapKey = "overlap", MostKey = "most", DeviceKey = "device", ArchitectureKey = "architecture";

    public string Name => PageMeasures.Areas;

    public string Summary => "the areas a detector you give names on a page, each with its score, place and size (run with --detector MODEL; without one only when asked for by name)";

    public string Of => "areas";

    public PageMeasureReads Reads => PageMeasureReads.Pixels;

    public IReadOnlySet<string> Keys { get; } = new OptionKeys(ModelKey, ScoreKey, OverlapKey, MostKey, DeviceKey, ArchitectureKey);

    public IReadOnlyList<MeasuredColumn> Columns { get; } =
    [
        MeasuredColumn.Word(Area, "the area's class, as the detector's model names it"),
        MeasuredColumn.Number(Score, "", 0.02, "how sure the detector is of it (0 to 1)") with { Tolerance = 0.1 },
        MeasuredColumn.Number(X, "share", 0.005, "its left edge, a share of the page's width") with { Tolerance = 0.01 },
        MeasuredColumn.Number(Y, "share", 0.005, "its top edge, a share of the page's height") with { Tolerance = 0.01 },
        MeasuredColumn.Number(Width, "share", 0.005, "its width, a share of the page's") with { Tolerance = 0.01 },
        MeasuredColumn.Number(Height, "share", 0.005, "its height, a share of the page's") with { Tolerance = 0.01 },
    ];

    /// <summary>The settings, with the detector they name (read on the first page, once).</summary>
    internal sealed class Settings(IReadOnlyDictionary<string, string> options, Func<IObjectDetector>? detector) : PageMeasureSettings(options)
    {
        private readonly Lock _gate = new();
        private readonly Lazy<IObjectDetector>? _detector = detector is null ? null : new Lazy<IObjectDetector>(detector, LazyThreadSafetyMode.ExecutionAndPublication);

        /// <summary>Whether there is a detector.</summary>
        public bool HasDetector => _detector is not null;

        /// <summary>What it finds: one page at a time, since a model runs on one device.</summary>
        public IReadOnlyList<Detection> Detect(ImageData page)
        {
            var own = _detector!.Value;
            lock (_gate)
            {
                return own.Detect(page);
            }
        }
    }

    /// <summary>Only with a detector: without one it has nothing to say of any page.</summary>
    public bool Runs(PageMeasureSettings settings) => settings is Settings { HasDetector: true };

    public PageMeasureSettings Read(IReadOnlyDictionary<string, string> options)
    {
        ArgumentNullException.ThrowIfNull(options);
        string? model = null, architecture = null;
        Device? device = null;
        var filter = new DetectorOptions();
        foreach (var (key, value) in options)
        {
            string what = $"The page measure {Name}'s {key}";
            switch (key.ToLowerInvariant())
            {
                case ModelKey:
                    model = value.Length == 0 ? null : File.Exists(value) || Directory.Exists(value) ? value : throw new ArgumentException($"{what} is a detector's model folder or file, and {value} is not there.", nameof(options));
                    break;
                case ScoreKey:
                    filter = filter with { MinScore = PageOptions.Number(what, value, 0, 1) };
                    break;
                case OverlapKey:
                    filter = filter with { IouThreshold = PageOptions.Number(what, value, 0, 1) };
                    break;
                case MostKey:
                    filter = filter with { MaxDetections = PageOptions.Integer(what, value, 1, 100_000) };
                    break;
                case DeviceKey:
                    device = Device.Parse(value);
                    break;
                case ArchitectureKey:
                    architecture = value;
                    break;
                default:
                    throw new ArgumentException($"The page measure {Name} takes {string.Join(", ", Keys)}, not '{key}'.", nameof(options));
            }
        }

        if (model is null)
        {
            return new Settings(options, null);
        }

        // Read now: a model that is no detector, or of a family nobody registered, is told before any page is measured.
        var read = ImageModels.Load(model, new ImageModelOptions { Device = device, Architecture = architecture });
        try
        {
            var detector = read.Detector(filter, device);
            return new Settings(options, () => detector);
        }
        catch (InvalidOperationException e)
        {
            read.Dispose();
            throw new ArgumentException($"The page measure {Name}'s {ModelKey}: {e.Message}", nameof(options), e);
        }
    }

    public void Measure(MeasuredPage page, PageMeasureSettings settings, MeasuredRows rows)
    {
        ArgumentNullException.ThrowIfNull(page);
        ArgumentNullException.ThrowIfNull(rows);
        var own = settings as Settings ?? (Settings)Read(settings.Options);
        if (!own.HasDetector)
        {
            rows.Unknown("no detector was given");
            return;
        }

        if (!page.HasPixels)
        {
            return;                                                              // nothing is on it
        }

        var image = page.Pixels;
        foreach (var found in own.Detect(image))
        {
            // Between the page's edges, however the model's boxes lie.
            float left = Math.Clamp(found.Box.X, 0, image.Width), top = Math.Clamp(found.Box.Y, 0, image.Height);
            float right = Math.Clamp(found.Box.X + found.Box.Width, 0, image.Width), bottom = Math.Clamp(found.Box.Y + found.Box.Height, 0, image.Height);
            if (right > left && bottom > top)
            {
                rows.Add(1, found.Label is { Length: > 0 } label ? label : $"class-{found.Class}", Math.Round(found.Score, 3), Share(left, image.Width), Share(top, image.Height),
                    Share(right - left, image.Width), Share(bottom - top, image.Height));
            }
        }
    }

    private static double Share(float value, int whole) => Math.Round(value / (double)whole, 4);
}
