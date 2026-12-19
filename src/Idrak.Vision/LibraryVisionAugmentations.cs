// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Imaging;

namespace Idrak.Vision;

/// <summary>
/// The augmentations a detection, segmentation or line pipeline is written with (<see cref="Augmentations.Parse"/>):
/// Idrak.Imaging's <c>flip</c> and <c>shift</c> (<see cref="LibraryAugmentations"/>) and Idrak.Vision's
/// <c>resized-crop</c> (width, height, scale, ratio, min_visibility), <c>rotation</c> (degrees, fill, p, min_visibility),
/// <c>affine</c> (degrees, translate, translate_x, translate_y, scale, shear, fill, p, min_visibility),
/// <c>color-jitter</c> (brightness, contrast, saturation, hue, p), <c>cutout</c> (p, scale, ratio, value, count),
/// <c>mosaic</c> (width, height, fill, p, min_visibility), <c>mixup</c> (alpha, p), <c>noise</c> (std, p) and
/// <c>resize</c> (width, height, keep_ratio, fill). A caller's own kinds are handed over and asked first.
/// </summary>
public static class LibraryVisionAugmentations
{
    /// <summary>"resized-crop": <see cref="RandomResizedCrop"/>.</summary>
    public static IAugmentationKind ResizedCrop { get; } = new AugmentationKind("resized-crop", o =>
    {
        o.Allow("width", "height", "scale", "ratio", "min_visibility");
        return new RandomResizedCrop(o.Integer("width", 0), o.Integer("height", 0), o.Range("scale", (0.08, 1)), o.Range("ratio", (3.0 / 4, 4.0 / 3)),
            o.Number("min_visibility", 0));
    });

    /// <summary>"rotation": <see cref="RandomAffine.Rotation"/>.</summary>
    public static IAugmentationKind Rotation { get; } = new AugmentationKind("rotation", o =>
    {
        o.Allow("degrees", "fill", "p", "min_visibility");
        return RandomAffine.Rotation(o.Number("degrees", 10), (float)o.Number("fill", 0), o.Number("p", 1), o.Number("min_visibility", 0));
    });

    /// <summary>"affine": <see cref="RandomAffine"/> (a single angle or shear d is the range -d:d).</summary>
    public static IAugmentationKind Affine { get; } = new AugmentationKind("affine", o =>
    {
        o.Allow("degrees", "translate", "translate_x", "translate_y", "scale", "shear", "fill", "p", "min_visibility");
        var degrees = Symmetric(o.Range("degrees", (0, 0)));
        double translate = o.Number("translate", 0);
        return new RandomAffine(degrees, (o.Number("translate_x", translate), o.Number("translate_y", translate)), o.Range("scale", (1, 1)), Symmetric(o.Range("shear", (0, 0))),
            (float)o.Number("fill", 0), o.Number("p", 1), o.Number("min_visibility", 0));
    });

    /// <summary>"color-jitter": <see cref="T:Idrak.Vision.ColorJitter"/>.</summary>
    public static IAugmentationKind ColorJitter { get; } = new AugmentationKind("color-jitter", o =>
    {
        o.Allow("brightness", "contrast", "saturation", "hue", "p");
        return new ColorJitter(o.Number("brightness", 0), o.Number("contrast", 0), o.Number("saturation", 0), o.Number("hue", 0), o.Number("p", 1));
    });

    /// <summary>"cutout": <see cref="T:Idrak.Vision.Cutout"/>.</summary>
    public static IAugmentationKind Cutout { get; } = new AugmentationKind("cutout", o =>
    {
        o.Allow("p", "scale", "ratio", "value", "count");
        return new Cutout(o.Number("p", 0.5), o.Range("scale", (0.02, 0.33)), o.Range("ratio", (0.3, 3.3)), (float)o.Number("value", 0), o.Integer("count", 1));
    });

    /// <summary>"mosaic": <see cref="T:Idrak.Vision.Mosaic"/>.</summary>
    public static IAugmentationKind Mosaic { get; } = new AugmentationKind("mosaic", o =>
    {
        o.Allow("width", "height", "fill", "p", "min_visibility");
        return new Mosaic(o.Integer("width", 0), o.Integer("height", 0), (float)o.Number("fill", 0.5), o.Number("p", 1), o.Number("min_visibility", 0));
    });

    /// <summary>"mixup": <see cref="T:Idrak.Vision.MixUp"/>.</summary>
    public static IAugmentationKind MixUp { get; } = new AugmentationKind("mixup", o =>
    {
        o.Allow("alpha", "p");
        return new MixUp(o.Number("alpha", 32), o.Number("p", 1));
    });

    /// <summary>"noise": <see cref="PixelNoise"/>.</summary>
    public static IAugmentationKind Noise { get; } = new AugmentationKind("noise", o =>
    {
        o.Allow("std", "p");
        return new PixelNoise(o.Number("std", 0.05), o.Number("p", 1));
    });

    /// <summary>"resize": <see cref="SampleResize"/> (width and height required).</summary>
    public static IAugmentationKind Resize { get; } = new AugmentationKind("resize", o =>
    {
        o.Allow("width", "height", "keep_ratio", "fill");
        int width = o.Integer("width", 0), height = o.Integer("height", 0);
        return new SampleResize(width > 0 ? width : throw new ArgumentException("resize needs width=N."), height > 0 ? height : throw new ArgumentException("resize needs height=N."),
            o.Flag("keep_ratio", false), (float)o.Number("fill", 0.5));
    });

    /// <summary>Idrak.Imaging's kinds, then Idrak.Vision's, in the order messages list them.</summary>
    public static IReadOnlyList<IAugmentationKind> All { get; } =
        Array.AsReadOnly<IAugmentationKind>([.. LibraryAugmentations.All, ResizedCrop, Rotation, Affine, ColorJitter, Cutout, Mosaic, MixUp, Noise, Resize]);

    /// <summary>
    /// The kind named <paramref name="name"/> (ignoring case): the first of <paramref name="own"/> with that name, else
    /// one of <see cref="All"/>; null when there is none.
    /// </summary>
    public static IAugmentationKind? Named(string name, IReadOnlyList<IAugmentationKind>? own = null) => AugmentationKind.Named(name, own, All);

    /// <summary>The pipeline written as text (<see cref="Augmentations.Parse"/>), its names <paramref name="own"/>'s first, then these.</summary>
    /// <exception cref="ArgumentException">An unknown augmentation (not registered) or option, or a bad value.</exception>
    public static IReadOnlyList<IAugmentation> Parse(string? text, IReadOnlyList<IAugmentationKind>? own = null) =>
        Augmentations.Parse(text, name => Named(name, own), () => AugmentationKind.Known(All, own));

    // A single number d (the range d:d) is the range -d:d, as torchvision reads a single angle.
    private static (double, double) Symmetric((double Low, double High) range) => range.Low == range.High ? (-Math.Abs(range.Low), Math.Abs(range.Low)) : range;
}
