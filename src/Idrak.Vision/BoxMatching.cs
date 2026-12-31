// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Numerics;
using Idrak.Vision.Abstractions;

namespace Idrak.Vision;

/// <summary>
/// Matching predictions to true objects (the library's <see cref="BoxMatchers"/>) and the quality matrices they read:
/// IoU or GIoU between two lists of boxes, and the cost a set predictor's outputs are matched by.
/// </summary>
public static class BoxMatching
{
    /// <summary>The IoU of every prediction with every truth, [predictions, truths] row-major.</summary>
    public static float[] IouMatrix(IReadOnlyList<BoundingBox> predictions, IReadOnlyList<BoundingBox> truths) => Matrix(predictions, truths, generalized: false);

    /// <summary>The generalized IoU (in [-1, 1]) of every prediction with every truth, [predictions, truths] row-major.</summary>
    public static float[] GeneralizedIouMatrix(IReadOnlyList<BoundingBox> predictions, IReadOnlyList<BoundingBox> truths) => Matrix(predictions, truths, generalized: true);

    private static float[] Matrix(IReadOnlyList<BoundingBox> predictions, IReadOnlyList<BoundingBox> truths, bool generalized)
    {
        ArgumentNullException.ThrowIfNull(predictions);
        ArgumentNullException.ThrowIfNull(truths);
        var result = new float[predictions.Count * truths.Count];
        for (int p = 0; p < predictions.Count; p++)
        {
            for (int g = 0; g < truths.Count; g++)
            {
                result[p * truths.Count + g] = generalized ? GeneralizedIou(predictions[p], truths[g]) : predictions[p].IntersectionOverUnion(truths[g]);
            }
        }

        return result;
    }

    /// <summary>The generalized IoU of two boxes: the IoU less the share of their enclosing box neither covers.</summary>
    public static float GeneralizedIou(BoundingBox a, BoundingBox b)
    {
        float intersection = a.IntersectionArea(b), union = a.Area + b.Area - intersection;
        float enclosing = (Math.Max(a.Right, b.Right) - Math.Min(a.X, b.X)) * (Math.Max(a.Bottom, b.Bottom) - Math.Min(a.Y, b.Y));
        float iou = union > 0 ? intersection / union : 0;
        return enclosing > 0 ? iou - (enclosing - union) / enclosing : iou;
    }

    /// <summary>
    /// The quality a set predictor's outputs are matched to the true objects by (higher is better), [predictions,
    /// truths]: the negated cost <c>classWeight · -p(truth's class) + l1Weight · L1(corners / scale) + giouWeight · -GIoU</c>,
    /// where <paramref name="classProbabilities"/> is [predictions, classes] (a softmax or sigmoid of the scores) and
    /// <paramref name="scale"/> divides the corners (the image's size, so the L1 term is in image fractions).
    /// </summary>
    public static float[] SetPredictionQuality(ReadOnlySpan<float> classProbabilities, int classes, IReadOnlyList<BoundingBox> predicted,
        IReadOnlyList<int> truthClasses, IReadOnlyList<BoundingBox> truthBoxes, float classWeight = 1f, float l1Weight = 5f, float giouWeight = 2f, float scale = 1f)
    {
        ArgumentNullException.ThrowIfNull(predicted);
        ArgumentNullException.ThrowIfNull(truthClasses);
        ArgumentNullException.ThrowIfNull(truthBoxes);
        int p = predicted.Count, g = truthBoxes.Count;
        if (classProbabilities.Length != p * classes || truthClasses.Count != g || truthClasses.Any(c => (uint)c >= (uint)classes) || !(scale > 0))
        {
            throw new ArgumentException($"Set matching takes [{p}, {classes}] class probabilities, a class in [0, {classes}) for each of the {g} truths and a positive scale.");
        }

        var quality = new float[p * g];
        for (int i = 0; i < p; i++)
        {
            var a = predicted[i];
            for (int j = 0; j < g; j++)
            {
                var b = truthBoxes[j];
                float l1 = (Math.Abs(a.X - b.X) + Math.Abs(a.Y - b.Y) + Math.Abs(a.Right - b.Right) + Math.Abs(a.Bottom - b.Bottom)) / scale;
                float cost = -classWeight * classProbabilities[i * classes + truthClasses[j]] + l1Weight * l1 - giouWeight * GeneralizedIou(a, b);
                quality[i * g + j] = -cost;
            }
        }

        return quality;
    }

    /// <summary>
    /// "iou-threshold" (torchvision's <c>Matcher</c>): each prediction to its best truth (the first of equals); below
    /// <see cref="BoxMatchOptions.NegativeThreshold"/> a negative, below <see cref="BoxMatchOptions.PositiveThreshold"/>
    /// ignored; with <see cref="BoxMatchOptions.AllowLowQuality"/> the predictions of each truth's best quality keep their
    /// best truth whatever the thresholds.
    /// </summary>
    public static int[] MatchByThreshold(ReadOnlyMemory<float> quality, int predictions, int truths, BoxMatchOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        if (!(options.NegativeThreshold <= options.PositiveThreshold))
        {
            throw new ArgumentException($"The negative threshold ({options.NegativeThreshold}) is at most the positive one ({options.PositiveThreshold}).", nameof(options));
        }

        var q = quality.Span;
        var matches = new int[predictions];
        var best = new int[predictions];
        for (int p = 0; p < predictions; p++)
        {
            int argmax = -1;
            float max = float.NegativeInfinity;
            for (int g = 0; g < truths; g++)
            {
                if (q[p * truths + g] > max || argmax < 0 && !float.IsNaN(q[p * truths + g]))
                {
                    (max, argmax) = (q[p * truths + g], g);
                }
            }

            best[p] = argmax;
            matches[p] = argmax < 0 || float.IsNegativeInfinity(max) || max < options.NegativeThreshold ? BoxMatchers.Negative
                : max < options.PositiveThreshold ? BoxMatchers.Ignored : argmax;
        }

        if (options.AllowLowQuality && truths > 0)
        {
            var top = new float[truths];                                          // each truth's best quality
            Array.Fill(top, float.NegativeInfinity);
            for (int p = 0; p < predictions; p++)
            {
                var row = q.Slice(p * truths, truths);
                for (int g = 0; g < row.Length; g++)
                {
                    top[g] = Math.Max(top[g], row[g]);
                }
            }

            for (int p = 0; p < predictions; p++)
            {
                var row = q.Slice(p * truths, truths);
                for (int g = 0; g < row.Length; g++)
                {
                    if (row[g] == top[g] && !float.IsNegativeInfinity(top[g]))
                    {
                        matches[p] = best[p];
                    }
                }
            }
        }

        return matches;
    }

    /// <summary>
    /// "top-k": each truth its <see cref="BoxMatchOptions.Candidates"/> best predictions, those that have at least
    /// <see cref="BoxMatchOptions.QualityShare"/> of its best one's quality (or <see cref="BoxMatchOptions.PositiveThreshold"/>
    /// when that is less); a truth nothing overlaps (a best quality of 0 or below) its best prediction alone. A prediction
    /// several truths pick goes to the one it fits best, and a truth left with none takes one back from a truth that has
    /// others. Of the rest, those with a quality of at least <see cref="BoxMatchOptions.NegativeThreshold"/> are ignored.
    /// </summary>
    public static int[] MatchTopK(ReadOnlyMemory<float> quality, int predictions, int truths, BoxMatchOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        RequireCandidates(options);
        if (predictions == 0 || truths == 0)
        {
            var none = new int[predictions];
            Array.Fill(none, BoxMatchers.Negative);
            return none;
        }

        var q = quality.Span;
        var picked = Best(q, predictions, truths, options.Candidates);
        int k = picked.Length / truths;
        for (int g = 0; g < truths; g++)
        {
            if (picked[g * k] < 0)
            {
                continue;
            }

            float top = q[picked[g * k] * truths + g], least = top <= 0 ? top : Math.Min(options.PositiveThreshold, options.QualityShare * top);
            for (int i = 1; i < k; i++)
            {
                int p = picked[g * k + i];
                if (p >= 0 && (top <= 0 || q[p * truths + g] < least))
                {
                    picked[g * k + i] = -1;
                }
            }
        }

        var matches = Share(q, predictions, truths, picked, k);
        for (int p = 0; p < predictions; p++)
        {
            if (matches[p] < 0)
            {
                float max = float.NegativeInfinity;
                foreach (float v in q.Slice(p * truths, truths))
                {
                    max = v > max ? v : max;
                }

                matches[p] = max >= options.NegativeThreshold ? BoxMatchers.Ignored : BoxMatchers.Negative;
            }
        }

        return matches;
    }

    /// <summary>"task-aligned" on a quality matrix alone, every score taken as 1: <see cref="AssignAligned"/>'s matches.</summary>
    public static int[] MatchAligned(ReadOnlyMemory<float> quality, int predictions, int truths, BoxMatchOptions options) =>
        AssignAligned(new BoxMatchRequest(quality, predictions, truths, options)).Matches;

    /// <summary>
    /// "task-aligned" (TOOD, Feng et al. 2021, arXiv:2108.07755): each truth the <see cref="BoxMatchOptions.Candidates"/>
    /// predictions of its highest t = score^a · IoU^b (<see cref="BoxMatchOptions.ScorePower"/>,
    /// <see cref="BoxMatchOptions.OverlapPower"/>; the score its class gets, the IoU of the predicted box); with
    /// <see cref="BoxMatchOptions.CenterInside"/>, among those whose centre (their anchor's, or without anchors their own) is in
    /// the truth, the nearest added when fewer than that are; without it, or when the request has no boxes, only those that
    /// overlap the truth when any does, else the nearest ones. A prediction several truths pick goes to the one it overlaps
    /// most, and a truth left with none takes one back. A match learns a confidence of t over its truth's highest t, times its
    /// truth's highest IoU; every other prediction is a negative.
    /// </summary>
    public static BoxAssignment AssignAligned(BoxMatchRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        var options = request.Options;
        RequireCandidates(options);
        int predictions = request.Predictions, truths = request.Truths, pairs = predictions * truths;
        var targets = new float[predictions];
        if (pairs == 0)
        {
            var none = new int[predictions];
            Array.Fill(none, BoxMatchers.Negative);
            return new BoxAssignment(none, targets);
        }

        var q = request.Quality.Span;
        var scores = request.Scores.Span;
        float[] rented = ArrayPool<float>.Shared.Rent(pairs);
        try
        {
            var t = rented.AsSpan(0, pairs);
            bool centred = Allowed(request, options.Candidates, t);
            for (int i = 0; i < pairs; i++)
            {
                if (t[i] == 0)
                {
                    // An overlap counts by score and IoU; without one (0, or below 0 where nothing overlaps the truth) by nearness.
                    t[i] = q[i] > 0 ? (scores.IsEmpty ? 1f : PortableMathF.Pow(scores[i], options.ScorePower)) * PortableMathF.Pow(q[i], options.OverlapPower) : q[i];
                }
            }

            var picked = Best(t, predictions, truths, options.Candidates);
            int k = picked.Length / truths;
            for (int i = 0; i < picked.Length && !centred; i++)
            {
                // A truth some prediction overlaps takes none that does not touch it: too few are fewer, never far ones.
                int g = i / k;
                if (picked[i] >= 0 && t[picked[i] * truths + g] <= 0 && t[picked[g * k] * truths + g] > 0)
                {
                    picked[i] = -1;
                }
            }

            var matches = Share(q, predictions, truths, picked, k);
            for (int g = 0; g < truths; g++)
            {
                float top = 0, overlap = 0;
                for (int i = 0; i < k && picked[g * k + i] >= 0; i++)
                {
                    int at = picked[g * k + i] * truths + g;
                    (top, overlap) = (Math.Max(top, t[at]), Math.Max(overlap, q[at]));
                }

                for (int i = 0; i < k && picked[g * k + i] >= 0; i++)
                {
                    int p = picked[g * k + i];
                    if (matches[p] == g && top > 0)
                    {
                        targets[p] = Math.Clamp(t[p * truths + g] / top * overlap, 0f, 1f);
                    }
                }
            }

            return new BoxAssignment(matches, targets);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(rented);
        }
    }

    private static void RequireCandidates(BoxMatchOptions options)
    {
        if (options.Candidates < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(options), options.Candidates, "Candidates is at least 1: each truth is given that many predictions at most.");
        }
    }

    // 0 for each pair whose anchor (or, without anchors, box) has its centre inside the truth, or is among the truth's `least`
    // nearest when fewer than that have; -∞ for the others. False, and 0 for every pair, without CenterInside or boxes.
    private static bool Allowed(BoxMatchRequest request, int least, Span<float> pairs)
    {
        pairs.Clear();
        ReadOnlySpan<float> anchors = request.Anchors.IsEmpty ? request.Boxes.Span : request.Anchors.Span, boxes = request.TruthBoxes.Span;
        if (!request.Options.CenterInside || anchors.IsEmpty || boxes.IsEmpty)
        {
            return false;
        }

        int predictions = request.Predictions, truths = request.Truths;
        var inside = new int[truths];
        for (int p = 0; p < predictions; p++)
        {
            float x = (anchors[4 * p] + anchors[4 * p + 2]) / 2, y = (anchors[4 * p + 1] + anchors[4 * p + 3]) / 2;
            for (int g = 0; g < truths; g++)
            {
                bool within = x > boxes[4 * g] && x < boxes[4 * g + 2] && y > boxes[4 * g + 1] && y < boxes[4 * g + 3];
                pairs[p * truths + g] = within ? 0f : float.NegativeInfinity;
                inside[g] += within ? 1 : 0;
            }
        }

        if (inside.All(n => n >= least))
        {
            return true;
        }

        // The nearest anchors of the truths too small to hold enough centres: their negated distances, ranked as qualities.
        int[] small = [.. Enumerable.Range(0, truths).Where(g => inside[g] < least)];
        float[] rented = ArrayPool<float>.Shared.Rent(predictions * small.Length);
        try
        {
            var near = rented.AsSpan(0, predictions * small.Length);
            for (int p = 0; p < predictions; p++)
            {
                float x = (anchors[4 * p] + anchors[4 * p + 2]) / 2, y = (anchors[4 * p + 1] + anchors[4 * p + 3]) / 2;
                for (int s = 0; s < small.Length; s++)
                {
                    int g = small[s];
                    float dx = x - (boxes[4 * g] + boxes[4 * g + 2]) / 2, dy = y - (boxes[4 * g + 1] + boxes[4 * g + 3]) / 2;
                    near[p * small.Length + s] = -(dx * dx + dy * dy);
                }
            }

            var nearest = Best(near, predictions, small.Length, least);
            int k = nearest.Length / small.Length;
            for (int i = 0; i < nearest.Length; i++)
            {
                if (nearest[i] >= 0)
                {
                    pairs[nearest[i] * truths + small[i / k]] = 0f;
                }
            }

            return true;
        }
        finally
        {
            ArrayPool<float>.Shared.Return(rented);
        }
    }

    // For each truth its k best predictions (highest first, the first of equals; -1 where there are fewer), [truths, k] with k
    // at most the predictions; pairs of -∞ or NaN are never picked. One walk of the matrix in its order.
    private static int[] Best(ReadOnlySpan<float> quality, int predictions, int truths, int k)
    {
        k = Math.Min(k, predictions);
        var index = new int[truths * k];
        var value = new float[truths * k];
        Array.Fill(index, -1);
        Array.Fill(value, float.NegativeInfinity);
        for (int p = 0; p < predictions; p++)
        {
            var row = quality.Slice(p * truths, truths);
            for (int g = 0; g < row.Length; g++)
            {
                int first = g * k, at = first + k - 1;
                float v = row[g];
                if (!(v > value[at]))
                {
                    continue;
                }

                for (; at > first && v > value[at - 1]; at--)
                {
                    (value[at], index[at]) = (value[at - 1], index[at - 1]);
                }

                (value[at], index[at]) = (v, p);
            }
        }

        return index;
    }

    // Each prediction's truth from the truths' picks [truths, k]: of several, the one of its highest quality (the first of
    // equals); a truth all of whose picks went to others takes its best one back from a truth that keeps another.
    private static int[] Share(ReadOnlySpan<float> quality, int predictions, int truths, int[] picked, int k)
    {
        var matches = new int[predictions];
        Array.Fill(matches, BoxMatchers.Negative);
        var held = new int[truths];
        for (int i = 0; i < picked.Length; i++)
        {
            int g = i / k, p = picked[i];
            if (p < 0)
            {
                continue;
            }

            int other = matches[p];
            if (other < 0 || quality[p * truths + g] > quality[p * truths + other])
            {
                matches[p] = g;
                held[g]++;
                if (other >= 0)
                {
                    held[other]--;
                }
            }
        }

        for (int g = 0; g < truths; g++)
        {
            for (int i = 0; i < k && held[g] == 0; i++)
            {
                int p = picked[g * k + i];
                if (p >= 0 && held[matches[p]] > 1)
                {
                    held[matches[p]]--;
                    matches[p] = g;
                    held[g] = 1;
                }
            }
        }

        return matches;
    }

    /// <summary>
    /// The IoU of every candidate (corners, [candidates, 4]) with every truth, [candidates, truths]: <see cref="IouMatrix"/>'s
    /// values, the truths a vector at a time. A truth no candidate overlaps is scored by its generalized IoU less 1 (below 0,
    /// so only a matcher that gives every truth a candidate matches it, to its nearest).
    /// </summary>
    internal static void Overlaps(ReadOnlySpan<float> candidates, IReadOnlyList<BoundingBox> truths, Span<float> quality)
    {
        int predictions = candidates.Length / 4, count = truths.Count, width = Vector<float>.Count;
        var sides = new float[count * 5];                                         // the truths by side: left, top, right, bottom, area
        for (int g = 0; g < count; g++)
        {
            var b = truths[g];
            (sides[g], sides[count + g], sides[2 * count + g], sides[3 * count + g], sides[4 * count + g]) = (b.X, b.Y, b.Right, b.Bottom, b.Area);
        }

        ReadOnlySpan<float> left = sides.AsSpan(0, count), top = sides.AsSpan(count, count), right = sides.AsSpan(2 * count, count), bottom = sides.AsSpan(3 * count, count),
            areas = sides.AsSpan(4 * count, count);
        var highest = new float[count];
        for (int p = 0; p < predictions; p++)
        {
            var box = BoundingBox.FromCorners(candidates[4 * p], candidates[4 * p + 1], candidates[4 * p + 2], candidates[4 * p + 3]);
            var row = quality.Slice(p * count, count);
            float x = box.X, y = box.Y, r = box.Right, b = box.Bottom, area = box.Area;
            int g = 0;
            for (; g <= count - width; g += width)
            {
                var w = Vector.Max(Vector<float>.Zero, Vector.Min(new Vector<float>(r), new Vector<float>(right[g..])) - Vector.Max(new Vector<float>(x), new Vector<float>(left[g..])));
                var h = Vector.Max(Vector<float>.Zero, Vector.Min(new Vector<float>(b), new Vector<float>(bottom[g..])) - Vector.Max(new Vector<float>(y), new Vector<float>(top[g..])));
                var intersection = w * h;
                var union = new Vector<float>(area) + new Vector<float>(areas[g..]) - intersection;
                var iou = Vector.ConditionalSelect(Vector.GreaterThan(union, Vector<float>.Zero), intersection / union, Vector<float>.Zero);
                iou.CopyTo(row[g..]);
                Vector.Max(iou, new Vector<float>(highest, g)).CopyTo(highest, g);
            }

            for (; g < count; g++)
            {
                row[g] = box.IntersectionOverUnion(truths[g]);
                highest[g] = Math.Max(highest[g], row[g]);
            }
        }

        for (int g = 0; g < count; g++)
        {
            if (!(highest[g] > 0))
            {
                for (int p = 0; p < predictions; p++)
                {
                    quality[p * count + g] = GeneralizedIou(BoundingBox.FromCorners(candidates[4 * p], candidates[4 * p + 1], candidates[4 * p + 2], candidates[4 * p + 3]), truths[g]) - 1f;
                }
            }
        }
    }

    /// <summary>
    /// "hungarian": the one-to-one assignment of the largest total quality (min(predictions, truths) pairs; the other
    /// predictions are negatives), by the Hungarian algorithm with potentials (Kuhn 1955, Munkres 1957) in O(n²·m), n the
    /// smaller side. Pairs of quality -∞ are never matched.
    /// </summary>
    public static int[] MatchOneToOne(ReadOnlyMemory<float> quality, int predictions, int truths, BoxMatchOptions options)
    {
        var matches = new int[predictions];
        Array.Fill(matches, BoxMatchers.Negative);
        if (predictions == 0 || truths == 0)
        {
            return matches;
        }

        var q = quality.Span;
        bool transposed = predictions > truths;
        int rows = transposed ? truths : predictions, columns = transposed ? predictions : truths;
        double finiteMax = 0;
        foreach (float v in q)
        {
            if (float.IsNaN(v) || float.IsPositiveInfinity(v))
            {
                throw new ArgumentException("Match qualities are finite numbers or -∞ (a forbidden pair).", nameof(quality));
            }

            if (!float.IsNegativeInfinity(v))
            {
                finiteMax = Math.Max(finiteMax, Math.Abs(v));
            }
        }

        // Costs (rows x columns, 1-based for the algorithm): the negated quality; a forbidden pair costs more than any
        // assignment of allowed pairs could.
        double forbidden = (finiteMax * 2 + 1) * (rows + 1);
        var cost = new double[(rows + 1) * (columns + 1)];
        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < columns; c++)
            {
                float v = transposed ? q[c * truths + r] : q[r * truths + c];
                cost[(r + 1) * (columns + 1) + c + 1] = float.IsNegativeInfinity(v) ? forbidden : -v;
            }
        }

        var assigned = Assign(cost, rows, columns);
        for (int c = 1; c <= columns; c++)
        {
            int r = assigned[c];
            if (r == 0)
            {
                continue;
            }

            int prediction = transposed ? c - 1 : r - 1, truth = transposed ? r - 1 : c - 1;
            if (!float.IsNegativeInfinity(q[prediction * truths + truth]))
            {
                matches[prediction] = truth;
            }
        }

        return matches;
    }

    // The Hungarian algorithm for rows <= columns on 1-based costs; returns, per column, its row (0: none).
    internal static int[] Assign(double[] cost, int rows, int columns)
    {
        int stride = columns + 1;
        var u = new double[rows + 1];
        var v = new double[columns + 1];
        var row = new int[columns + 1];
        var way = new int[columns + 1];
        var minimum = new double[columns + 1];
        var used = new bool[columns + 1];
        for (int i = 1; i <= rows; i++)
        {
            row[0] = i;
            int j0 = 0;
            Array.Fill(minimum, double.PositiveInfinity);
            Array.Clear(used);
            do
            {
                used[j0] = true;
                int i0 = row[j0], j1 = 0;
                double delta = double.PositiveInfinity;
                for (int j = 1; j <= columns; j++)
                {
                    if (used[j])
                    {
                        continue;
                    }

                    double reduced = cost[i0 * stride + j] - u[i0] - v[j];
                    if (reduced < minimum[j])
                    {
                        (minimum[j], way[j]) = (reduced, j0);
                    }

                    if (minimum[j] < delta)
                    {
                        (delta, j1) = (minimum[j], j);
                    }
                }

                for (int j = 0; j <= columns; j++)
                {
                    if (used[j])
                    {
                        u[row[j]] += delta;
                        v[j] -= delta;
                    }
                    else
                    {
                        minimum[j] -= delta;
                    }
                }

                j0 = j1;
            }
            while (row[j0] != 0);

            do
            {
                int j1 = way[j0];
                row[j0] = row[j1];
                j0 = j1;
            }
            while (j0 != 0);
        }

        return row;
    }
}
