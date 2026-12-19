// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Vision.Abstractions;

/// <summary>
/// A measure of a detector or a segmenter over a test set: add its answers image by image, then <see cref="Compute"/>.
/// <see cref="IDetectionMetric"/> takes detections, <see cref="ISegmentationMetric"/> masks.
/// </summary>
public interface IVisionMetric
{
    /// <summary>Its name (<c>coco</c>).</summary>
    string Name { get; }

    /// <summary>Forgets every image added.</summary>
    void Reset();

    /// <summary>
    /// The values over every image added so far, by name, the metric's headline value first (<c>map</c> for detection,
    /// <c>miou</c> for segmentation). A value that has no images to stand on is NaN.
    /// </summary>
    IReadOnlyDictionary<string, double> Compute();
}

/// <summary>A detection metric: the detections of each image against its true objects.</summary>
public interface IDetectionMetric : IVisionMetric
{
    /// <summary>
    /// Adds one image: the detector's <paramref name="predictions"/> and the <paramref name="truths"/> (crowd and difficult
    /// objects count neither way, as COCO and Pascal VOC have it).
    /// </summary>
    void Add(IReadOnlyList<Detection> predictions, IReadOnlyList<ObjectAnnotation> truths);
}

/// <summary>A segmentation metric: each image's predicted mask against its true one.</summary>
public interface ISegmentationMetric : IVisionMetric
{
    /// <summary>Adds one image's predicted and true masks (the same size).</summary>
    void Add(SegmentationMask predicted, SegmentationMask expected);
}

/// <summary>What a metric is created with (<see cref="IVisionMetricKind"/>); each reads what it needs.</summary>
public sealed record VisionMetricOptions
{
    /// <summary>The number of classes (segmentation: required; detection: 0 to take the classes from the images).</summary>
    public int Classes { get; init; }

    /// <summary>Segmentation: pixels of this true class are left out (as a "void" label), or null for none.</summary>
    public int? IgnoreClass { get; init; }

    /// <summary>Detection: the most detections of an image that count, the best first (COCO's 100).</summary>
    public int MaxDetections { get; init; } = 100;

    /// <summary>The class names, for the per-class values' keys (<c>ap/cat</c>); the indices when null.</summary>
    public IReadOnlyList<string>? ClassNames { get; init; }
}

/// <summary>
/// A kind of vision metric: its name, the task it measures (known without making one) and how one is made for the options.
/// </summary>
public interface IVisionMetricKind
{
    /// <summary>Its name, which a caller's list is asked by (one of the library's <see cref="VisionMetrics.Names"/>, or its own).</summary>
    string Name { get; }

    /// <summary>The task it measures: <see cref="ImageTask.Detection"/> (an <see cref="IDetectionMetric"/>) or <see cref="ImageTask.Segmentation"/> (an <see cref="ISegmentationMetric"/>).</summary>
    ImageTask Task { get; }

    /// <summary>A fresh metric for <paramref name="options"/>.</summary>
    IVisionMetric Create(VisionMetricOptions options);
}

/// <summary>
/// The vision metrics by name, case ignored. The library's: "coco" (COCO's mean average precision, IoU 0.5 to 0.95, with
/// AP50, AP75, by size and AR100; <see cref="CocoAveragePrecision"/>), "voc" and "voc07" (Pascal VOC's AP at IoU 0.5, every
/// recall point or 11; <see cref="VocAveragePrecision"/>) and "miou" (each class's IoU and their mean, pixel and class
/// accuracy, frequency-weighted IoU; <see cref="SegmentationMetrics"/>). A metric of one's own implements
/// <see cref="IVisionMetricKind"/> and is handed over in a list, asked by its <see cref="IVisionMetricKind.Name"/> before
/// the library's; another name is not registered.
/// </summary>
public static class VisionMetrics
{
    private static readonly IVisionMetricKind Coco = new Kind("coco", ImageTask.Detection, o => new CocoAveragePrecision(o));

    private static readonly IVisionMetricKind Voc = new Kind("voc", ImageTask.Detection, o => new VocAveragePrecision(o, elevenPoints: false));

    private static readonly IVisionMetricKind Voc07 = new Kind("voc07", ImageTask.Detection, o => new VocAveragePrecision(o, elevenPoints: true));

    private static readonly IVisionMetricKind MeanIou = new Kind("miou", ImageTask.Segmentation, o => new SegmentationMetrics(
        o.Classes > 0 ? o.Classes : throw new ArgumentException("A segmentation metric needs the number of classes (VisionMetricOptions.Classes)."), o.IgnoreClass, o.ClassNames));

    // The library's, in the order Names lists them.
    private static readonly IVisionMetricKind[] Library = [Coco, Voc, Voc07, MeanIou];

    /// <summary>The library's metrics' names.</summary>
    public static IReadOnlyList<string> Names { get; } = [.. Library.Select(k => k.Name)];

    /// <summary>The metric kind <paramref name="name"/> (case ignored): the first of <paramref name="own"/> of that name, else the library's.</summary>
    /// <exception cref="NotSupportedException">Neither has it: the message names both lists.</exception>
    public static IVisionMetricKind Of(string name, IReadOnlyList<IVisionMetricKind>? own = null)
    {
        ArgumentNullException.ThrowIfNull(name);
        if (own is not null)
        {
            foreach (var kind in own)
            {
                if (kind.Name.Equals(name, StringComparison.OrdinalIgnoreCase))
                {
                    return kind;
                }
            }
        }

        foreach (var kind in Library)
        {
            if (kind.Name.Equals(name, StringComparison.OrdinalIgnoreCase))
            {
                return kind;
            }
        }

        throw new NotSupportedException($"The vision metric '{name}' is not registered (the library's: {string.Join(", ", Names)}; handed over: {HandedOver.Names(own, k => k.Name)}).");
    }

    /// <summary>A fresh metric <paramref name="name"/> (see <see cref="Of"/>) for <paramref name="options"/>.</summary>
    /// <exception cref="NotSupportedException">The name is not registered.</exception>
    public static IVisionMetric Create(string name, VisionMetricOptions? options = null, IReadOnlyList<IVisionMetricKind>? own = null) =>
        Of(name, own).Create(options ?? new());

    /// <summary>A fresh detection metric <paramref name="name"/> (see <see cref="Of"/>).</summary>
    /// <exception cref="NotSupportedException">The name is not registered.</exception>
    /// <exception cref="ArgumentException">The metric does not measure detections.</exception>
    public static IDetectionMetric Detection(string name, VisionMetricOptions? options = null, IReadOnlyList<IVisionMetricKind>? own = null)
    {
        var kind = Of(name, own);
        return kind.Task == ImageTask.Detection && kind.Create(options ?? new()) is IDetectionMetric metric ? metric
            : throw new ArgumentException($"The vision metric '{name}' does not measure detections.");
    }

    /// <summary>A fresh segmentation metric <paramref name="name"/> (see <see cref="Of"/>).</summary>
    /// <exception cref="NotSupportedException">The name is not registered.</exception>
    /// <exception cref="ArgumentException">The metric does not measure segmentation masks.</exception>
    public static ISegmentationMetric Segmentation(string name, VisionMetricOptions options, IReadOnlyList<IVisionMetricKind>? own = null)
    {
        var kind = Of(name, own);
        return kind.Task == ImageTask.Segmentation && kind.Create(options) is ISegmentationMetric metric ? metric
            : throw new ArgumentException($"The vision metric '{name}' does not measure segmentation masks.");
    }

    // A library metric kind as a function and its task.
    private sealed class Kind(string name, ImageTask task, Func<VisionMetricOptions, IVisionMetric> create) : IVisionMetricKind
    {
        public string Name => name;

        public ImageTask Task => task;

        public IVisionMetric Create(VisionMetricOptions options) => create(options);

        public override string ToString() => name;
    }
}
