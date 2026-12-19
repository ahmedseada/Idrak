// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Vision.Abstractions;

/// <summary>The settings of a box matcher (<see cref="BoxMatchers"/>); each matcher reads those it has.</summary>
public sealed record BoxMatchOptions
{
    /// <summary>Threshold matching: a prediction whose best quality is at least this is matched to that truth (default 0.5).</summary>
    public float PositiveThreshold { get; init; } = 0.5f;

    /// <summary>
    /// Threshold matching: a prediction whose best quality is below this is a negative (default 0.4); between the two
    /// thresholds it is ignored (<see cref="BoxMatchers.Ignored"/>), neither trained as an object nor as background.
    /// </summary>
    public float NegativeThreshold { get; init; } = 0.4f;

    /// <summary>
    /// Threshold matching: every truth also keeps the predictions of its own best quality, even below the thresholds
    /// (torchvision's <c>allow_low_quality_matches</c>), so no object goes without a prediction (default false).
    /// </summary>
    public bool AllowLowQuality { get; init; }
}

/// <summary>
/// Assigns predictions (anchors, or a set predictor's outputs) to the true objects from a quality matrix
/// [predictions, truths] (row-major, higher is better: an IoU, or a negated cost). The result holds, for each prediction, the index of its truth,
/// <see cref="BoxMatchers.Negative"/> or <see cref="BoxMatchers.Ignored"/>. A quality of -∞ forbids the pair.
/// </summary>
public interface IBoxMatcher
{
    /// <summary>Its name, which a caller's list is asked by (the library's "iou-threshold" and "hungarian", or one of its own).</summary>
    string Name { get; }

    /// <summary>The assignment of each of <paramref name="predictions"/> predictions to one of <paramref name="truths"/> truths (or none).</summary>
    int[] Match(ReadOnlyMemory<float> quality, int predictions, int truths, BoxMatchOptions options);
}

/// <summary>
/// The box matchers by name, case ignored. The library's: "iou-threshold" (each prediction to its best truth when the
/// quality passes <see cref="BoxMatchOptions.PositiveThreshold"/>, a negative below
/// <see cref="BoxMatchOptions.NegativeThreshold"/>, ignored between; torchvision's <c>Matcher</c>) and "hungarian" (one to
/// one, the largest total quality, by the Hungarian algorithm in O(n³): set prediction). A matcher of one's own implements
/// <see cref="IBoxMatcher"/> and is handed over in a list, asked by its <see cref="IBoxMatcher.Name"/> before the
/// library's; another name is not registered. Build quality matrices with <see cref="BoxMatching"/>.
/// </summary>
public static class BoxMatchers
{
    /// <summary>A prediction matched to no object: background.</summary>
    public const int Negative = -1;

    /// <summary>A prediction left out of training (between the thresholds).</summary>
    public const int Ignored = -2;

    /// <summary>"iou-threshold": threshold matching.</summary>
    public const string Threshold = "iou-threshold";

    /// <summary>"hungarian": optimal one-to-one matching.</summary>
    public const string Hungarian = "hungarian";

    private static readonly IBoxMatcher ByThreshold = new Matcher(Threshold, BoxMatching.MatchByThreshold);

    private static readonly IBoxMatcher OneToOne = new Matcher(Hungarian, BoxMatching.MatchOneToOne);

    /// <summary>The library's matchers' names.</summary>
    public static IReadOnlyList<string> Names { get; } = [Threshold, Hungarian];

    /// <summary>
    /// The matcher <paramref name="name"/> (case ignored): the first of <paramref name="own"/> of that name, else the
    /// library's.
    /// </summary>
    /// <exception cref="NotSupportedException">Neither has it: the message names both lists.</exception>
    public static IBoxMatcher Of(string name, IReadOnlyList<IBoxMatcher>? own = null)
    {
        ArgumentNullException.ThrowIfNull(name);
        if (own is not null)
        {
            foreach (var matcher in own)
            {
                if (matcher.Name.Equals(name, StringComparison.OrdinalIgnoreCase))
                {
                    return matcher;
                }
            }
        }

        if (name.Equals(Threshold, StringComparison.OrdinalIgnoreCase))
        {
            return ByThreshold;
        }

        if (name.Equals(Hungarian, StringComparison.OrdinalIgnoreCase))
        {
            return OneToOne;
        }

        throw new NotSupportedException($"The box matcher '{name}' is not registered (the library's: {string.Join(", ", Names)}; handed over: {HandedOver.Names(own, m => m.Name)}).");
    }

    /// <summary>
    /// The assignment of each of <paramref name="predictions"/> predictions by the matcher <paramref name="name"/> (see
    /// <see cref="Of"/>), its answer checked: one entry per prediction, each a truth's index, <see cref="Negative"/> or
    /// <see cref="Ignored"/>.
    /// </summary>
    /// <exception cref="ArgumentException">The quality matrix is not [predictions, truths].</exception>
    /// <exception cref="NotSupportedException">The name is not registered.</exception>
    /// <exception cref="InvalidOperationException">The matcher answered outside its contract.</exception>
    public static int[] Match(string name, ReadOnlyMemory<float> quality, int predictions, int truths, BoxMatchOptions? options = null, IReadOnlyList<IBoxMatcher>? own = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(predictions);
        ArgumentOutOfRangeException.ThrowIfNegative(truths);
        if (quality.Length != (long)predictions * truths)
        {
            throw new ArgumentException($"{quality.Length} qualities are not {predictions} predictions x {truths} truths.", nameof(quality));
        }

        var matches = Of(name, own).Match(quality, predictions, truths, options ?? new());
        if (matches.Length != predictions)
        {
            throw new InvalidOperationException($"The box matcher '{name}' gave {matches.Length} assignments for {predictions} predictions.");
        }

        foreach (int m in matches)
        {
            if (m < Ignored || m >= truths)
            {
                throw new InvalidOperationException($"The box matcher '{name}' gave the assignment {m}, outside [{Ignored}, {truths}).");
            }
        }

        return matches;
    }

    // A library matcher as a function.
    private sealed class Matcher(string name, Func<ReadOnlyMemory<float>, int, int, BoxMatchOptions, int[]> match) : IBoxMatcher
    {
        public string Name => name;

        public int[] Match(ReadOnlyMemory<float> quality, int predictions, int truths, BoxMatchOptions options) => match(quality, predictions, truths, options);

        public override string ToString() => name;
    }
}
