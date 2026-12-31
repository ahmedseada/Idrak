// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Audio;

/// <summary>
/// The words of a transcription with their times (<see cref="TranscriptSegment.Words"/>), from the encoder step each label
/// was read at: what a recognizer whose decoding tells the steps gives, whatever its tokenizer. A word is a stretch of the
/// text between white space, with the punctuation that touches it; text written without spaces is one word a stretch. A word
/// starts with its first label and ends with its last.
/// </summary>
public static class WordTimes
{
    /// <summary>
    /// The words <paramref name="labels"/> write: label i read at step <paramref name="starts"/>[i] for
    /// <paramref name="lengths"/>[i] steps (at least one) with the log-probability <paramref name="logProbs"/>[i].
    /// </summary>
    /// <param name="labels">The labels of the text, in order.</param>
    /// <param name="starts">Each label's first step.</param>
    /// <param name="lengths">Each label's steps.</param>
    /// <param name="logProbs">Each label's log-probability.</param>
    /// <param name="secondsPerStep">How long a step is.</param>
    /// <param name="offset">When step 0 is, in seconds.</param>
    /// <param name="end">When the sound ends: no word ends after it.</param>
    /// <param name="text">The text some labels write (the tokenizer's decoding).</param>
    /// <exception cref="ArgumentException">Not a start, a length and a log-probability for each label.</exception>
    public static IReadOnlyList<TranscriptWord> FromSteps(ReadOnlySpan<int> labels, ReadOnlySpan<int> starts, ReadOnlySpan<int> lengths, ReadOnlySpan<float> logProbs,
        double secondsPerStep, double offset, double end, Func<int[], string> text)
    {
        ArgumentNullException.ThrowIfNull(text);
        if (starts.Length != labels.Length || lengths.Length != labels.Length || logProbs.Length != labels.Length)
        {
            throw new ArgumentException($"{labels.Length} labels have a start, a length and a log-probability each; got {starts.Length}, {lengths.Length} and {logProbs.Length}.", nameof(starts));
        }

        var words = new List<TranscriptWord>();
        var ranges = new List<Range>();
        string current = "";                                                     // the word so far, and the labels that write it
        int first = 0, last = -1;
        // The text is decoded from the start of the word before, not of the whole: a tokenizer that marks a word by the space
        // before it needs the label before to keep that space.
        int anchor = 0, known = 0;
        for (int i = 0; i < labels.Length; i++)
        {
            string written = text(labels[anchor..(i + 1)].ToArray());
            Split(written, ranges);
            if (known > 0 && ranges.Count >= known)
            {
                string grown = written[ranges[known - 1]];
                if (grown != current)
                {
                    (current, last) = (grown, i);
                }
            }

            if (ranges.Count <= known)
            {
                continue;                                                        // it goes on with the word, or writes only space
            }

            int previous = known > 0 ? first : i;
            for (int k = known; k < ranges.Count; k++)
            {
                Close(labels, starts, lengths, logProbs);
                (current, first, last) = (written[ranges[k]], i, i);             // a label that writes several words gives each its own time
            }

            anchor = previous;
            Split(text(labels[anchor..(i + 1)].ToArray()), ranges);
            known = ranges.Count;
        }

        Close(labels, starts, lengths, logProbs);
        return words;

        void Close(ReadOnlySpan<int> labels, ReadOnlySpan<int> starts, ReadOnlySpan<int> lengths, ReadOnlySpan<float> logProbs)
        {
            if (current.Length == 0)
            {
                return;
            }

            double sum = 0;
            for (int i = first; i <= last; i++)
            {
                sum += logProbs[i];
            }

            double from = offset + starts[first] * secondsPerStep, to = offset + (starts[last] + Math.Max(1, lengths[last])) * secondsPerStep;
            words.Add(new TranscriptWord(Math.Min(from, end), Math.Min(Math.Max(from, to), end), current, (float)(sum / (last - first + 1))));
        }
    }

    /// <summary>
    /// The words of a CTC reading: <paramref name="labels"/> aligned to the <paramref name="steps"/> rows of
    /// <paramref name="logProbs"/> they were decoded from (<see cref="CtcAlignment.Viterbi(ReadOnlySpan{float}, int, int, ReadOnlySpan{int}, int)"/>),
    /// then as <see cref="FromSteps"/>.
    /// </summary>
    public static IReadOnlyList<TranscriptWord> FromCtc(ReadOnlySpan<float> logProbs, int steps, int classes, ReadOnlySpan<int> labels, int blank,
        double secondsPerStep, double offset, double end, Func<int[], string> text)
    {
        ArgumentNullException.ThrowIfNull(text);
        if (labels.Length == 0)
        {
            return [];
        }

        var path = CtcAlignment.Viterbi(logProbs, steps, classes, labels, blank);
        var scores = new float[labels.Length];
        for (int i = 0; i < scores.Length; i++)
        {
            float sum = 0;
            for (int t = 0; t < path.Lengths[i]; t++)
            {
                sum += logProbs[(path.Starts[i] + t) * classes + labels[i]];
            }

            scores[i] = sum / Math.Max(1, path.Lengths[i]);
        }

        return FromSteps(labels, path.Starts, path.Lengths, scores, secondsPerStep, offset, end, text);
    }

    // The stretches of `text` between white space.
    private static void Split(string text, List<Range> ranges)
    {
        ranges.Clear();
        int from = -1;
        for (int i = 0; i <= text.Length; i++)
        {
            bool space = i == text.Length || char.IsWhiteSpace(text[i]);
            if (!space && from < 0)
            {
                from = i;
            }
            else if (space && from >= 0)
            {
                ranges.Add(from..i);
                from = -1;
            }
        }
    }
}
