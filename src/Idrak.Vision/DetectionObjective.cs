// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Runtime.ExceptionServices;
using Idrak.Vision.Abstractions;

namespace Idrak.Vision;

/// <summary>Which of a detector's boxes its matcher compares with the true ones (<see cref="DetectionObjectiveOptions.MatchOn"/>).</summary>
public enum DetectionMatchBoxes
{
    /// <summary>
    /// What suits the matcher: the predicted boxes for one that asks for them (<see cref="BoxMatchInputs.PredictedBoxes"/>: those that
    /// give each truth a set number of candidates), else ("iou-threshold") the head's anchors when it gives them (<see cref="DetectionCandidates.Anchors"/>),
    /// whose overlaps stay as they are while the predictions gather on the large objects.
    /// </summary>
    Auto,

    /// <summary>The boxes the network predicts at this step.</summary>
    Predicted,

    /// <summary>The head's anchors; a head without them is refused.</summary>
    Anchors,
}

/// <summary>
/// What the objectness term's sum is divided by (<see cref="DetectionObjectiveOptions.ObjectnessBalance"/>); of a head without
/// one, <see cref="Separate"/> divides the class term, which then scores the background, and the others leave it to the matched.
/// </summary>
public enum ObjectnessBalance
{
    /// <summary>The candidates scored, matched and background: a gentle pull, the confidences rising slowly when an image has thousands of candidates.</summary>
    Candidates,

    /// <summary>The matched candidates, as the box and class terms: the background pulls with its whole number, which can keep a small network from starting.</summary>
    Matched,

    /// <summary>
    /// Each side by its own number, the matched candidates' part by the matched and the background's by all candidates: an object
    /// pulls as much as in the box and class terms however many candidates an image has, so large faint objects are kept too.
    /// </summary>
    Separate,

    /// <summary>What suits the matcher: <see cref="Separate"/> for one that reads the scores ("task-aligned"), <see cref="Candidates"/> for the others.</summary>
    Auto,
}

/// <summary>How <see cref="DetectionObjective"/> matches and scores a detector's candidates; every name is a registry's.</summary>
public sealed record DetectionObjectiveOptions
{
    /// <summary>
    /// The <see cref="BoxMatchers"/> entry that assigns candidates to true objects. The default, "task-aligned", gives each
    /// object, small or large, the same number of its best candidates, for any head: with or without an objectness or anchors.
    /// "iou-threshold" (the default before) gives an object every candidate that overlaps it enough: with thousands of candidates
    /// an image and no anchors, the large objects take most of them and small ones few or none. "top-k" gives each its nearest,
    /// "hungarian" one, by the set-prediction quality (<see cref="BoxMatching.SetPredictionQuality"/>).
    /// </summary>
    public string Matcher { get; init; } = BoxMatchers.TaskAligned;

    /// <summary>The matcher's settings (default: 10 candidates a truth for the matchers by count; for "iou-threshold" 0.5 and 0.4, every truth keeping its best candidates).</summary>
    public BoxMatchOptions Match { get; init; } = new() { AllowLowQuality = true };

    /// <summary>Which boxes the matcher compares with the true ones (default <see cref="DetectionMatchBoxes.Auto"/>: what suits the matcher).</summary>
    public DetectionMatchBoxes MatchOn { get; init; } = DetectionMatchBoxes.Auto;

    /// <summary>The <see cref="VisionLosses"/> entry for the matched candidates' boxes against their truths' (default "giou").</summary>
    public string BoxLoss { get; init; } = "giou";

    /// <summary>The <see cref="VisionLosses"/> entry for the class logits against one-hot targets (default "focal").</summary>
    public string ClassLoss { get; init; } = "focal";

    /// <summary>The losses' settings (their reduction is ignored: each candidate's loss is weighted and summed here).</summary>
    public VisionLossOptions Losses { get; init; } = new();

    /// <summary>The weight of the box term (default 1).</summary>
    public float BoxWeight { get; init; } = 1f;

    /// <summary>The weight of the class term (default 1).</summary>
    public float ClassWeight { get; init; } = 1f;

    /// <summary>The weight of the objectness term, when the head has one (default 1).</summary>
    public float ObjectnessWeight { get; init; } = 1f;

    /// <summary>What the objectness term is divided by (default <see cref="ObjectnessBalance.Auto"/>: what suits the matcher).</summary>
    public ObjectnessBalance ObjectnessBalance { get; init; } = ObjectnessBalance.Auto;

    /// <summary>The objectness term's focal α, a matched candidate's share against a background one's 1 - α; below 0 (the default) both weigh 1.</summary>
    public float ObjectnessAlpha { get; init; } = -1f;

    /// <summary>The objectness term's focal γ: how much candidates already told apart are faded (default 0: a plain binary cross-entropy).</summary>
    public float ObjectnessGamma { get; init; }

    /// <summary>Set matching: what the L1 term of the quality divides the corners by (the network input's size; default 1).</summary>
    public float Scale { get; init; } = 1f;
}

/// <summary>
/// The training loss of a detector: its candidates (<see cref="DetectionCandidates"/>, from the head of
/// its decoder, <see cref="IDetectionHeadKind"/>) matched to each image's true boxes by a registered <see cref="BoxMatchers">matcher</see>
/// (their anchors, when the head gives them, or their predicted boxes: <see cref="DetectionObjectiveOptions.MatchOn"/>), then the
/// matched candidates' boxes scored by a registered <see cref="VisionLosses">box loss</see> and the class logits by a
/// registered class loss (one-hot targets: the matched truth's class, nothing for background), each summed over the
/// candidates and divided by the matched count (at least 1). With an objectness logit the class loss reads the matched
/// candidates only, and a binary cross-entropy (focal with <see cref="DetectionObjectiveOptions.ObjectnessGamma"/>) teaches the
/// objectness (background 0, matched 1 or the matcher's own target), divided as <see cref="DetectionObjectiveOptions.ObjectnessBalance"/>
/// says; without one, every candidate not ignored learns its class scores, a match its class with 1. Candidates the matcher
/// ignores count nowhere.
/// </summary>
public static class DetectionObjective
{
    /// <summary>
    /// The loss (a scalar with gradients to the candidates) of <paramref name="candidates"/> against each image's
    /// <paramref name="boxes"/> (in the network input's pixels) and <paramref name="labels"/>.
    /// </summary>
    /// <exception cref="ArgumentException">The images disagree in number, a label is not one of the candidates' classes, or the options match anchors the head does not give.</exception>
    public static Tensor Loss(DetectionCandidates candidates, IReadOnlyList<IReadOnlyList<BoundingBox>> boxes, IReadOnlyList<IReadOnlyList<int>> labels,
        DetectionObjectiveOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(candidates);
        ArgumentNullException.ThrowIfNull(boxes);
        ArgumentNullException.ThrowIfNull(labels);
        options ??= new DetectionObjectiveOptions();
        int n = candidates.Images, p = candidates.Candidates, c = candidates.Classes, rows = n * p;
        if (candidates.Boxes.Rank != 3 || candidates.Boxes.Shape[2] != 4 || candidates.ClassLogits.Rank != 3 || candidates.ClassLogits.Shape[0] != n
            || candidates.ClassLogits.Shape[1] != p || candidates.Objectness is { } o && (o.Rank != 2 || o.Shape[0] != n || o.Shape[1] != p)
            || !candidates.Anchors.IsEmpty && candidates.Anchors.Length != 4 * p)
        {
            throw new ArgumentException("Detection candidates are boxes [N, P, 4], class logits [N, P, classes], an objectness [N, P] or none, and anchors [P, 4] or none.", nameof(candidates));
        }

        if (boxes.Count != n || labels.Count != n)
        {
            throw new ArgumentException($"{n} images of candidates, {boxes.Count} of boxes and {labels.Count} of labels.");
        }

        for (int i = 0; i < n; i++)
        {
            if (boxes[i].Count != labels[i].Count || labels[i].Any(k => (uint)k >= (uint)c))
            {
                throw new ArgumentException($"Image {i}: {boxes[i].Count} boxes and {labels[i].Count} labels, each a class below {c}.");
            }
        }

        var assignments = Match(candidates, boxes, labels, options);
        int matched = 0, ignored = 0;
        foreach (var assignment in assignments)
        {
            foreach (int m in assignment is null ? [] : assignment.Matches)
            {
                matched += m >= 0 ? 1 : 0;
                ignored += m == BoxMatchers.Ignored ? 1 : 0;
            }
        }

        // The matched rows with what they learn: only they are read back from the outputs, so a step's targets are as large
        // as its objects, not as its candidates.
        var index = new int[matched];
        var boxTargets = new float[matched * 4];
        for (int i = 0, at = 0; i < n; i++)
        {
            var matches = assignments[i]?.Matches ?? [];
            for (int k = 0; k < matches.Length; k++)
            {
                if (matches[k] < 0)
                {
                    continue;
                }

                var truth = boxes[i][matches[k]];
                index[at] = i * p + k;
                (boxTargets[4 * at], boxTargets[4 * at + 1], boxTargets[4 * at + 2], boxTargets[4 * at + 3]) = (truth.X, truth.Y, truth.Right, truth.Bottom);
                at++;
            }
        }

        // The tensors below join the step's graph (as a composed loss's do): the caller's tensor scope releases them after
        // the backward pass.
        var device = candidates.Boxes.Device;
        float normalizer = Math.Max(1, matched);
        var lossOptions = options.Losses with { Reduction = LossReduction.None };
        var boxRows = candidates.Boxes.Reshape(rows, 4);
        var classRows = candidates.ClassLogits.Reshape(rows, c);
        var picked = matched == 0 ? null : Tensor.Indices(index, device);
        var total = picked is null ? boxRows.Sum() * 0f                            // nothing matched: the boxes learn nothing, and stay in the graph
            : Total(VisionLosses.Get(options.BoxLoss).Compute(boxRows.EmbeddingLookup(picked), Tensor.From(boxTargets, [matched, 4], device), lossOptions), matched)
              * (options.BoxWeight / normalizer);
        var classLoss = VisionLosses.Get(options.ClassLoss);
        float scored = Math.Max(1, rows - ignored);
        bool separate = options.ObjectnessBalance == ObjectnessBalance.Separate
            || options.ObjectnessBalance == ObjectnessBalance.Auto && (BoxMatchers.Get(options.Matcher).Reads & BoxMatchInputs.Scores) != 0;
        if (candidates.Objectness is not { } logits)
        {
            return total + (separate ? AllClasses(classLoss, classRows, assignments, labels, p, c, ignored, lossOptions, scored / normalizer) * (options.ClassWeight / scored)
                : AllClasses(classLoss, classRows, assignments, labels, p, c, ignored, lossOptions) * (options.ClassWeight / normalizer));
        }

        if (picked is null)
        {
            total += classRows.Sum() * 0f;
        }
        else
        {
            var targets = new float[matched * c];
            for (int k = 0; k < matched; k++)
            {
                int i = index[k] / p;
                targets[k * c + labels[i][assignments[i]!.Matches[index[k] - i * p]]] = 1f;
            }

            total += Total(classLoss.Compute(classRows.EmbeddingLookup(picked), Tensor.From(targets, [matched, c], device), lossOptions), matched) * (options.ClassWeight / normalizer);
        }

        // The objectness of every candidate not ignored: 0 for the background, 1 (or the matcher's own target) for a match.
        float[] rented = ArrayPool<float>.Shared.Rent(rows);
        try
        {
            var values = rented.AsSpan(0, rows);
            values.Clear();
            foreach (int row in index)
            {
                values[row] = assignments[row / p]!.Targets?[row % p] ?? 1f;
            }

            var objectLoss = DetectionLosses.Focal(logits, Tensor.From(values, [n, p], device), options.ObjectnessAlpha, options.ObjectnessGamma, LossReduction.None);
            if (separate || ignored > 0)
            {
                values.Fill(1f);
                foreach (int row in separate ? index : [])
                {
                    values[row] = scored / normalizer;                          // divided by `scored` below: 1 / the matched
                }

                for (int i = 0; i < n; i++)
                {
                    var matches = assignments[i]?.Matches ?? [];
                    for (int k = 0; k < matches.Length; k++)
                    {
                        if (matches[k] == BoxMatchers.Ignored)
                        {
                            values[i * p + k] = 0f;
                        }
                    }
                }

                objectLoss *= Tensor.From(values, [n, p], device);
            }

            float over = options.ObjectnessBalance == ObjectnessBalance.Matched ? normalizer : scored;
            return total + objectLoss.Sum() * (options.ObjectnessWeight / over);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(rented);
        }
    }

    // Whether the matcher compares the head's anchors, not its predictions, with the true boxes.
    private static bool OnAnchors(DetectionCandidates candidates, IBoxMatcher matcher, DetectionObjectiveOptions options)
    {
        if (options.MatchOn == DetectionMatchBoxes.Anchors && candidates.Anchors.IsEmpty)
        {
            throw new ArgumentException("MatchOn = Anchors needs a head that gives its anchors (DetectionCandidates.Anchors); this one gives none.", nameof(options));
        }

        return options.MatchOn switch
        {
            DetectionMatchBoxes.Anchors => true,
            DetectionMatchBoxes.Predicted => false,
            _ => (matcher.Reads & BoxMatchInputs.PredictedBoxes) == 0 && !candidates.Anchors.IsEmpty,
        };
    }

    // Each image's assignment (null for one without objects: all background), the images spread over the CPU's threads for
    // the library's own matchers (an app's is called for one image after another).
    private static BoxAssignment?[] Match(DetectionCandidates candidates, IReadOnlyList<IReadOnlyList<BoundingBox>> boxes, IReadOnlyList<IReadOnlyList<int>> labels,
        DetectionObjectiveOptions options)
    {
        int n = candidates.Images, p = candidates.Candidates, c = candidates.Classes;
        var matcher = BoxMatchers.Get(options.Matcher);
        bool library = BoxMatchers.Origin(options.Matcher) == Overrides.Library;
        bool set = string.Equals(options.Matcher, BoxMatchers.Hungarian, StringComparison.OrdinalIgnoreCase);
        bool scored = !set && (matcher.Reads & BoxMatchInputs.Scores) != 0;
        bool onAnchors = OnAnchors(candidates, matcher, options);
        var assignments = new BoxAssignment?[n];
        if (p == 0 || boxes.All(b => b.Count == 0))
        {
            return assignments;
        }

        // What the matcher reads of the outputs, in pooled buffers: a batch's scores are its largest host copy, and every step needs one.
        float[]? predictions = onAnchors ? null : Read(candidates.Boxes), logits = set || scored ? Read(candidates.ClassLogits) : null,
            objectness = scored && candidates.Objectness is { } o ? Read(o) : null;
        ReadOnlyMemory<float> corners = predictions ?? candidates.Anchors;
        try
        {
            if (library && n > 1)
            {
                try
                {
                    Parallel.For(0, n, new ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, ComputeResources.MaxCpuThreads) }, Assign);
                }
                catch (AggregateException e) when (e.InnerExceptions.Count > 0)
                {
                    ExceptionDispatchInfo.Throw(e.InnerExceptions[0]);
                }
            }
            else
            {
                for (int i = 0; i < n; i++)
                {
                    Assign(i);
                }
            }
        }
        finally
        {
            foreach (var buffer in new[] { predictions, logits, objectness })
            {
                if (buffer is not null)
                {
                    ArrayPool<float>.Shared.Return(buffer);
                }
            }
        }

        return assignments;

        static float[] Read(Tensor values)
        {
            float[] buffer = ArrayPool<float>.Shared.Rent(values.Size);
            values.CopyTo(buffer.AsSpan(0, values.Size));
            return buffer;
        }

        void Assign(int i)
        {
            var truths = boxes[i];
            int g = truths.Count, pairs = p * g;
            if (g == 0)
            {
                return;
            }

            var mine = corners.Slice(onAnchors ? 0 : 4 * i * p, 4 * p);
            if (set)
            {
                var predicted = new BoundingBox[p];
                for (int k = 0; k < p; k++)
                {
                    predicted[k] = BoundingBox.FromCorners(mine.Span[4 * k], mine.Span[4 * k + 1], mine.Span[4 * k + 2], mine.Span[4 * k + 3]);
                }

                var probabilities = new float[p * c];
                for (int k = 0; k < probabilities.Length; k++)
                {
                    probabilities[k] = Sigmoid(logits![i * p * c + k]);
                }

                assignments[i] = BoxMatchers.Assign(matcher, new BoxMatchRequest(
                    BoxMatching.SetPredictionQuality(probabilities, c, predicted, labels[i], truths, scale: options.Scale), p, g, options.Match) { Anchors = candidates.Anchors, Boxes = mine });
                return;
            }

            // The library's matchers keep nothing of a request, so its matrices come from the pool.
            float[] quality = library ? ArrayPool<float>.Shared.Rent(pairs) : new float[pairs];
            float[]? scores = !scored ? null : library ? ArrayPool<float>.Shared.Rent(pairs) : new float[pairs];
            try
            {
                BoxMatching.Overlaps(mine.Span, truths, quality.AsSpan(0, pairs));
                if (scores is not null)
                {
                    for (int k = 0; k < p; k++)
                    {
                        int row = i * p + k;
                        float seen = objectness is null ? 1f : Sigmoid(objectness[row]);
                        for (int j = 0; j < g; j++)
                        {
                            // A pair without overlap ranks by nearness alone: its score is not read.
                            scores[k * g + j] = quality[k * g + j] > 0 ? seen * Sigmoid(logits![row * c + labels[i][j]]) : 0f;
                        }
                    }
                }

                var truthCorners = new float[4 * g];
                for (int j = 0; j < g; j++)
                {
                    (truthCorners[4 * j], truthCorners[4 * j + 1], truthCorners[4 * j + 2], truthCorners[4 * j + 3]) = (truths[j].X, truths[j].Y, truths[j].Right, truths[j].Bottom);
                }

                assignments[i] = BoxMatchers.Assign(matcher, new BoxMatchRequest(quality.AsMemory(0, pairs), p, g, options.Match)
                {
                    Anchors = candidates.Anchors, Boxes = mine, TruthBoxes = truthCorners, Scores = scores is null ? default : scores.AsMemory(0, pairs),
                });
            }
            finally
            {
                if (library)
                {
                    ArrayPool<float>.Shared.Return(quality);
                    if (scores is not null)
                    {
                        ArrayPool<float>.Shared.Return(scores);
                    }
                }
            }
        }
    }

    // The class loss of a head without an objectness: every candidate not ignored against its truth's class (one-hot, or the
    // matcher's target for it), the background against none.
    private static Tensor AllClasses(IVisionLoss loss, Tensor classRows, BoxAssignment?[] assignments, IReadOnlyList<IReadOnlyList<int>> labels, int p, int c, int ignored,
        VisionLossOptions options, float matchedWeight = 1f)
    {
        int kept = assignments.Length * p - ignored;
        if (kept == 0)
        {
            return classRows.Sum() * 0f;
        }

        int[]? index = ignored == 0 ? null : new int[kept];
        float[] rented = ArrayPool<float>.Shared.Rent(kept * c);
        try
        {
            var targets = rented.AsSpan(0, kept * c);
            targets.Clear();
            for (int i = 0, at = 0; i < assignments.Length; i++)
            {
                var assignment = assignments[i];
                for (int k = 0; k < p; k++)
                {
                    int m = assignment?.Matches[k] ?? BoxMatchers.Negative;
                    if (m == BoxMatchers.Ignored)
                    {
                        continue;
                    }

                    if (m >= 0)
                    {
                        targets[at * c + labels[i][m]] = 1f;                    // not the matcher's own target: a focal loss learns little from a share of 1
                    }

                    if (index is not null)
                    {
                        index[at] = i * p + k;
                    }

                    at++;
                }
            }

            var logits = index is null ? classRows : classRows.EmbeddingLookup(Tensor.Indices(index, classRows.Device));
            var losses = loss.Compute(logits, Tensor.From(targets, [kept, c], classRows.Device), options);
            if (matchedWeight != 1f && losses.Size % kept == 0)
            {
                var weights = rented.AsSpan(0, kept);
                weights.Fill(1f);
                for (int i = 0, at = 0; i < assignments.Length; i++)
                {
                    for (int k = 0; k < p; k++)
                    {
                        int m = assignments[i]?.Matches[k] ?? BoxMatchers.Negative;
                        if (m != BoxMatchers.Ignored)
                        {
                            weights[at++] = m >= 0 ? matchedWeight : 1f;
                        }
                    }
                }

                losses = losses.Reshape(kept, losses.Size / kept).Sum(1) * Tensor.From(weights, [kept], classRows.Device);
            }

            return Total(losses, kept);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(rented);
        }
    }

    // Σ loss, which has a value (or several) for each of the rows.
    private static Tensor Total(Tensor loss, int rows) => loss.Size % rows == 0 ? loss.Sum()
        : throw new InvalidOperationException($"A loss of {loss.Size} values for {rows} candidates.");

    private static float Sigmoid(float x) => 1f / (1f + PortableMathF.Exp(-x));
}
