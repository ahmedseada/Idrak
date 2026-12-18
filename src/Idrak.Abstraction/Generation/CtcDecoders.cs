// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;

namespace Idrak.Abstraction.Generation;

/// <summary>One reading of a sequence: its labels (repeats collapsed, blanks dropped) and their log-probability.</summary>
/// <param name="Labels">The labels, in order.</param>
/// <param name="LogProbability">The decoder's score: the log-probability of the best path for "greedy", of the labels
/// summed over the paths the beam kept for "beam".</param>
public sealed record CtcHypothesis(int[] Labels, float LogProbability);

/// <summary>What a CTC decoder is asked for.</summary>
public sealed record CtcDecodeOptions
{
    /// <summary>The blank class (default 0).</summary>
    public int Blank { get; init; }

    /// <summary>How many readings to return, the most likely first (default 1).</summary>
    public int Results { get; init; } = 1;

    /// <summary>The prefixes a beam search keeps after each step (default 10).</summary>
    public int BeamWidth { get; init; } = 10;

    /// <summary>
    /// Per-step pruning for a beam search: only the <see cref="TopClasses"/> most likely classes of a step extend the
    /// prefixes (null: every class). With many classes and few likely ones per step it is much faster for the same result.
    /// </summary>
    public int? TopClasses { get; init; }

    /// <summary>
    /// Per-step pruning for a beam search: classes whose log-probability at a step is below this extend no prefix
    /// (null: none skipped). The step's most likely class is always kept.
    /// </summary>
    public float? MinLogProbability { get; init; }
}

/// <summary>A CTC decoder: reads a sequence's per-step log-probabilities as label sequences (<see cref="CtcDecoders"/> names the library's).</summary>
public interface ICtcDecoder
{
    /// <summary>
    /// Reads one sequence's log-probabilities, <paramref name="steps"/> rows of <paramref name="classes"/> (a log-softmax per
    /// step, as a network trained with CTC gives them), as label sequences, the most likely first.
    /// </summary>
    IReadOnlyList<CtcHypothesis> Decode(ReadOnlyMemory<float> logProbs, int steps, int classes, CtcDecodeOptions options);
}

/// <summary>
/// The library's CTC decoders by name, case ignored: <see cref="Greedy"/> (the best path: the most likely class at each
/// step, repeats collapsed and blanks dropped) and <see cref="Beam"/> (prefix beam search, Hannun et al., with
/// <see cref="CtcDecodeOptions.BeamWidth"/> and per-step pruning). A decoder of one's own (a lexicon, a language model)
/// implements <see cref="ICtcDecoder"/> and is handed to whatever decodes; another name is not registered.
/// </summary>
public static class CtcDecoders
{
    /// <summary>"greedy": the best path.</summary>
    public const string Greedy = "greedy";

    /// <summary>"beam": prefix beam search.</summary>
    public const string Beam = "beam";

    /// <summary>The library's decoders' names.</summary>
    public static IReadOnlyList<string> Names { get; } = [Greedy, Beam];

    /// <summary>The library's decoder <paramref name="name"/> (case ignored).</summary>
    /// <exception cref="ArgumentException">The name is not one of the library's: the message names them.</exception>
    public static ICtcDecoder Of(string name)
    {
        ArgumentNullException.ThrowIfNull(name);
        if (name.Equals(Greedy, StringComparison.OrdinalIgnoreCase))
        {
            return GreedyDecoder.Instance;
        }

        if (name.Equals(Beam, StringComparison.OrdinalIgnoreCase))
        {
            return BeamDecoder.Instance;
        }

        throw new ArgumentException($"The CTC decoder '{name}' is not registered (the library's: {Greedy}, {Beam}).", nameof(name));
    }

    private sealed class GreedyDecoder : ICtcDecoder
    {
        public static readonly GreedyDecoder Instance = new();

        public IReadOnlyList<CtcHypothesis> Decode(ReadOnlyMemory<float> logProbs, int steps, int classes, CtcDecodeOptions options) =>
            CtcDecoding.Greedy(logProbs, steps, classes, options);

        public override string ToString() => Greedy;
    }

    private sealed class BeamDecoder : ICtcDecoder
    {
        public static readonly BeamDecoder Instance = new();

        public IReadOnlyList<CtcHypothesis> Decode(ReadOnlyMemory<float> logProbs, int steps, int classes, CtcDecodeOptions options) =>
            CtcDecoding.BeamSearch(logProbs, steps, classes, options);

        public override string ToString() => Beam;
    }
}
