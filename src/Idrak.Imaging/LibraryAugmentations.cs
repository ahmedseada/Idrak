// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging;

/// <summary>
/// The augmentations Idrak.Imaging holds, by name in a pipeline's text (<see cref="Augmentations.Parse"/>):
/// <c>flip</c> (<see cref="RandomFlip"/>: horizontal, vertical, p) and <c>shift</c> (<see cref="RandomShift"/>: pixels,
/// fill). Idrak.Vision's <c>LibraryVisionAugmentations</c> reads these beside its own; a caller's own kinds are handed over
/// and asked first.
/// </summary>
public static class LibraryAugmentations
{
    /// <summary>"flip": a random horizontal and/or vertical flip (horizontal true, vertical false, p 0.5 unless given).</summary>
    public static IAugmentationKind Flip { get; } = new AugmentationKind("flip", o =>
    {
        o.Allow("horizontal", "vertical", "p");
        return new RandomFlip(o.Flag("horizontal", true), o.Flag("vertical", false), o.Number("p", 0.5));
    });

    /// <summary>"shift": a random shift of up to <c>pixels</c> each way, the uncovered pixels filled with <c>fill</c> (0).</summary>
    public static IAugmentationKind Shift { get; } = new AugmentationKind("shift", o =>
    {
        o.Allow("pixels", "fill");
        return new RandomShift(o.Integer("pixels", 0), (float)o.Number("fill", 0));
    });

    /// <summary>The kinds, in the order messages list them.</summary>
    public static IReadOnlyList<IAugmentationKind> All { get; } = Array.AsReadOnly<IAugmentationKind>([Flip, Shift]);

    /// <summary>
    /// The kind named <paramref name="name"/> (ignoring case): the first of <paramref name="own"/> with that name, else
    /// one of <see cref="All"/>; null when there is none.
    /// </summary>
    public static IAugmentationKind? Named(string name, IReadOnlyList<IAugmentationKind>? own = null) => AugmentationKind.Named(name, own, All);

    /// <summary>The pipeline written as text (<see cref="Augmentations.Parse"/>), its names <paramref name="own"/>'s first, then these.</summary>
    /// <exception cref="ArgumentException">An unknown augmentation (not registered) or option, or a bad value.</exception>
    public static IReadOnlyList<IAugmentation> Parse(string? text, IReadOnlyList<IAugmentationKind>? own = null) =>
        Augmentations.Parse(text, name => Named(name, own), () => AugmentationKind.Known(All, own));
}

/// <summary>An augmentation kind as its name and a function of its options (<see cref="AugmentationFactory"/>).</summary>
/// <param name="name">Its name in a pipeline's text.</param>
/// <param name="create">Makes the augmentation for its options, refusing those it does not take.</param>
public sealed class AugmentationKind(string name, AugmentationFactory create) : IAugmentationKind
{
    /// <inheritdoc/>
    public string Name { get; } = string.IsNullOrWhiteSpace(name) ? throw new ArgumentException("An augmentation kind needs a name.", nameof(name)) : name;

    /// <inheritdoc/>
    public IAugmentation Create(AugmentationOptions options) => create(options);

    /// <inheritdoc/>
    public override string ToString() => Name;

    /// <summary>The first of <paramref name="own"/>, then of <paramref name="library"/>, named <paramref name="name"/> (ignoring case); null when none is.</summary>
    public static IAugmentationKind? Named(string name, IReadOnlyList<IAugmentationKind>? own, IReadOnlyList<IAugmentationKind> library)
    {
        ArgumentNullException.ThrowIfNull(name);
        ArgumentNullException.ThrowIfNull(library);
        string trimmed = name.Trim();
        if (own is not null)
        {
            foreach (var kind in own)
            {
                if (kind.Name.Equals(trimmed, StringComparison.OrdinalIgnoreCase))
                {
                    return kind;
                }
            }
        }

        foreach (var kind in library)
        {
            if (kind.Name.Equals(trimmed, StringComparison.OrdinalIgnoreCase))
            {
                return kind;
            }
        }

        return null;
    }

    /// <summary>The names there are, for messages: <paramref name="library"/>'s, then those <paramref name="own"/> hands over.</summary>
    public static string Known(IReadOnlyList<IAugmentationKind> library, IReadOnlyList<IAugmentationKind>? own) =>
        $"the library's: {string.Join(", ", library.Select(k => k.Name))}{(own is { Count: > 0 } ? $"; handed over: {string.Join(", ", own.Select(k => k.Name))}" : "")}";
}
