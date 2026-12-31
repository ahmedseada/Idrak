// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;
using Idrak;
using Idrak.Vision;
using Idrak.Vision.Abstractions;

// Which candidates of a detector learn which true box, and the loss that follows: threshold matching on the anchors, top-k and
// task-aligned matching, the objectness balanced by the matched candidates, focal, or on a matcher's own targets. Checked against
// torchvision, PyTorch and the published formulas (tests/Idrak.Tests/data/vision-detection/assignment.json, written by
// tools/pytorch/vision_assignment_reference.py).
internal abstract partial class Tests
{
    private static readonly Lazy<JsonObject> AssignmentReference = new(() => JsonNode.Parse(File.ReadAllText(
        Path.Combine(DataFolder(), "vision-detection", "assignment.json")))!.AsObject());

    // A matcher as a function of the whole request.
    private sealed class RequestMatcher(string name, BoxMatchInputs reads, Func<BoxMatchRequest, BoxAssignment> assign) : IBoxMatcher
    {
        public string Name => name;

        public string Summary => "a test's matcher";

        public BoxMatchInputs Reads => reads;

        public BoxAssignment Assign(BoxMatchRequest request) => assign(request);

        public int[] Match(ReadOnlyMemory<float> quality, int predictions, int truths, BoxMatchOptions options) => assign(new BoxMatchRequest(quality, predictions, truths, options)).Matches;
    }

    private static BoundingBox[] CornerBoxes(ReadOnlySpan<float> corners)
    {
        var boxes = new BoundingBox[corners.Length / 4];
        for (int i = 0; i < boxes.Length; i++)
        {
            boxes[i] = BoundingBox.FromCorners(corners[4 * i], corners[4 * i + 1], corners[4 * i + 2], corners[4 * i + 3]);
        }

        return boxes;
    }

    private static float Logistic(float x) => 1f / (1f + MathF.Exp(-x));

    internal static void AssignmentMatchesReferences(Device device)
    {
        _ = device;
        var c = AssignmentReference.Value;
        float[] anchors = FloatArray(c["anchors"]), predicted = FloatArray(c["predicted"]), logits = FloatArray(c["logits"]), objectness = FloatArray(c["objectness"]);
        int p = anchors.Length / 4, classes = (int)c["classes"]!;
        AssertClose(FloatArray(c["iou"]), BoxMatching.IouMatrix(CornerBoxes(anchors), CornerBoxes(FloatArray(c["truths"]![0]))), 1e-6f, "the anchors' IoU");
        foreach (var (kind, name, options) in new[]
                 {
                     ("threshold", BoxMatchers.Threshold, new BoxMatchOptions { AllowLowQuality = true }), ("threshold_predicted", BoxMatchers.Threshold, new BoxMatchOptions { AllowLowQuality = true }),
                     ("top_k", BoxMatchers.TopK, new BoxMatchOptions { Candidates = 5 }), ("task_aligned", BoxMatchers.TaskAligned, new BoxMatchOptions { Candidates = 6 }),
                     ("task_aligned_free", BoxMatchers.TaskAligned, new BoxMatchOptions { Candidates = 6, CenterInside = false }),
                     ("task_aligned_centers", BoxMatchers.TaskAligned, new BoxMatchOptions { Candidates = 6 }),
                 })
        {
            for (int image = 0; image < 2; image++)
            {
                float[] corners = FloatArray(c["truths"]![image]);
                int[] labels = [.. c["labels"]![image]!.AsArray().Select(v => (int)v!)];
                bool moved = kind is not ("threshold" or "top_k");
                var truths = CornerBoxes(corners);
                var boxes = CornerBoxes(moved ? predicted.AsSpan(image * 4 * p, 4 * p) : anchors);
                float[] quality = BoxMatching.IouMatrix(boxes, truths), scores = new float[p * truths.Length];
                for (int g = 0; g < truths.Length; g++)
                {
                    // A truth nothing overlaps goes by nearness: its generalized IoU less 1 (as DetectionObjective gives it).
                    bool apart = Enumerable.Range(0, p).All(i => quality[i * truths.Length + g] <= 0);
                    for (int i = 0; i < p; i++)
                    {
                        quality[i * truths.Length + g] = apart ? BoxMatching.GeneralizedIou(boxes[i], truths[g]) - 1 : quality[i * truths.Length + g];
                        scores[i * truths.Length + g] = Logistic(objectness[image * p + i]) * Logistic(logits[(image * p + i) * classes + labels[g]]);
                    }
                }

                var got = BoxMatchers.Assign(name, new BoxMatchRequest(quality, p, truths.Length, options) 
                    { Anchors = kind == "task_aligned_centers" ? default : anchors, Boxes = moved ? predicted.AsMemory(image * 4 * p, 4 * p) : anchors, TruthBoxes = corners, Scores = scores });
                var expected = c["assignments"]![kind]![image]!;
                int[] matches = [.. expected["matches"]!.AsArray().Select(v => (int)v!)];
                Check(got.Matches.SequenceEqual(matches), $"{kind}, image {image}: [{string.Join(", ", got.Matches)}], the reference [{string.Join(", ", matches)}]");
                Check(got.Targets is null == expected["targets"] is null, $"{kind}, image {image}: targets of its own");
                if (got.Targets is { } targets)
                {
                    AssertClose(FloatArray(expected["targets"]), targets, 2e-5f, $"{kind}, image {image}: targets");
                }

                Check(Enumerable.Range(0, truths.Length).All(got.Matches.Contains), $"{kind}, image {image}: a truth without a candidate");
            }
        }

        // Every truth keeps a candidate where there are enough, however the truths crowd (by the centres, whose nearest are added); the same answer
        // every time; none ignored by task-aligned.
        var random = new Random(4);
        for (int round = 0; round < 60; round++)
        {
            int n = random.Next(1, 90), g = random.Next(1, Math.Min(n, 12) + 1);
            BoundingBox Box(float most) => new(random.NextSingle() * 50, random.NextSingle() * 50, 1 + random.NextSingle() * most, 1 + random.NextSingle() * most);
            BoundingBox[] some = [.. Enumerable.Range(0, n).Select(_ => Box(30))], truths = [.. Enumerable.Range(0, g).Select(_ => Box(12))];
            float[] Corners(BoundingBox[] boxes) => [.. boxes.SelectMany(b => new[] { b.X, b.Y, b.Right, b.Bottom })];
            float[] quality = BoxMatching.IouMatrix(some, truths);
            var request = new BoxMatchRequest(quality, n, g, new BoxMatchOptions { Candidates = n, CenterInside = round % 2 == 0 }) { Anchors = Corners(some), TruthBoxes = Corners(truths), Scores = quality.Select(_ => random.NextSingle()).ToArray() };
            foreach (string name in new[] { BoxMatchers.TopK, BoxMatchers.TaskAligned })
            {
                var got = BoxMatchers.Assign(name, request);
                Check(got.Matches.SequenceEqual(BoxMatchers.Assign(name, request).Matches), $"{name}: the same answer every time");
                Check(got.Targets is null || got.Targets.Zip(got.Matches).All(t => t.First is >= 0 and <= 1 && (t.Second >= 0 || t.First == 0)), $"{name}: targets in [0, 1], 0 for the background");
                Check(name != BoxMatchers.TaskAligned || (!request.Options.CenterInside || Enumerable.Range(0, g).All(got.Matches.Contains)) && !got.Matches.Contains(BoxMatchers.Ignored),
                    $"{name}: {n} predictions, {g} truths: [{string.Join(", ", got.Matches)}]");
            }
        }

        foreach (string name in new[] { BoxMatchers.TopK, BoxMatchers.TaskAligned })
        {
            Check(BoxMatchers.Match(name, Array.Empty<float>(), 3, 0).SequenceEqual([-1, -1, -1]) && BoxMatchers.Match(name, Array.Empty<float>(), 0, 3).Length == 0, $"{name}: empty sides");
            ExpectRefusal<ArgumentOutOfRangeException>(() => BoxMatchers.Match(name, new[] { 0.5f }, 1, 1, new BoxMatchOptions { Candidates = 0 }), "Candidates", $"{name}: no candidates at all");
        }

        Check(BoxMatchers.Match(BoxMatchers.TopK, new[] { 0.9f, 0.5f, 0.46f, 0.44f, 0.3f }, 5, 1).SequenceEqual([0, 0, 0, -2, -1]), "top-k: half the best one's quality, then ignored, then background");
        Check(BoxMatchers.Match(BoxMatchers.TopK, new[] { 0.9f, 0.5f, 0.46f, 0.44f, 0.3f }, 5, 1, new() { Candidates = 1, NegativeThreshold = 1 }).SequenceEqual([0, -1, -1, -1, -1]), "top-k: one candidate");
        Check(BoxMatchers.Match(BoxMatchers.TaskAligned, new[] { 0f, 0f, 0.9f, 0f, 0.2f }, 5, 1).SequenceEqual([-1, -1, 0, -1, 0]), "task-aligned: fewer than its candidates, never one that does not touch the truth");
        Check(BoxMatchers.Match(BoxMatchers.TaskAligned, new[] { -1.9f, -1.2f, -1.4f, -1.8f }, 4, 1, new() { Candidates = 2 }).SequenceEqual([-1, 0, 0, -1]), "task-aligned: the nearest for a truth nothing overlaps");
        ExpectRefusal<ArgumentException>(() => BoxMatchers.Assign(BoxMatchers.TaskAligned, new BoxMatchRequest(new[] { 0.5f }, 1, 1, new())), "reads the scores", "task-aligned without scores");
        ExpectRefusal<ArgumentException>(() => BoxMatchers.Assign(BoxMatchers.Threshold, new BoxMatchRequest(new[] { 0.5f }, 1, 1, new()) { Anchors = new float[8] }), "8 anchor corners", "anchors of another number");
    }

    internal static void AssignmentObjectives(Device device)
    {
        var c = AssignmentReference.Value;
        float[] anchors = FloatArray(c["anchors"]), predicted = FloatArray(c["predicted"]), logits = FloatArray(c["logits"]), objectness = FloatArray(c["objectness"]);
        int p = anchors.Length / 4, classes = (int)c["classes"]!;
        IReadOnlyList<IReadOnlyList<BoundingBox>> truths = [.. c["truths"]!.AsArray().Select(t => CornerBoxes(FloatArray(t)))];
        IReadOnlyList<IReadOnlyList<int>> labels = [.. c["labels"]!.AsArray().Select(l => (IReadOnlyList<int>)[.. l!.AsArray().Select(v => (int)v!)])];
        DetectionCandidates Candidates(bool gradients, bool withAnchors = true) => new(Tensor.From(predicted, [2, p, 4], device, requiresGrad: gradients),
            Tensor.From(logits, [2, p, classes], device, requiresGrad: gradients), Tensor.From(objectness, [2, p], device, requiresGrad: gradients)) { Anchors = withAnchors ? anchors : default };
        foreach (var o in c["objectives"]!.AsArray())
        {
            string kind = (string)o!["matcher"]!;
            float[] weights = FloatArray(o["weights"]);
            var options = new DetectionObjectiveOptions
            {
                Matcher = kind switch { "top_k" => BoxMatchers.TopK, "task_aligned" => BoxMatchers.TaskAligned, _ => BoxMatchers.Threshold },
                Match = new BoxMatchOptions { AllowLowQuality = true, Candidates = kind == "top_k" ? 5 : 6 },
                MatchOn = kind switch { "threshold_predicted" => DetectionMatchBoxes.Predicted, "top_k" => DetectionMatchBoxes.Anchors, _ => DetectionMatchBoxes.Auto },
                ObjectnessBalance = (bool)o["matched_balance"]! ? ObjectnessBalance.Matched : ObjectnessBalance.Candidates,
                ObjectnessAlpha = (float)o["alpha"]!, ObjectnessGamma = (float)o["gamma"]!, BoxWeight = weights[0], ClassWeight = weights[1], ObjectnessWeight = weights[2],
            };
            using var scope = new TensorScope();
            var candidates = Candidates(gradients: true);
            var loss = DetectionObjective.Loss(candidates, truths, labels, options);
            float expected = (float)o["loss"]!;
            Check(MathF.Abs(loss.Item() - expected) <= 1e-5f * Math.Max(1, expected), $"{kind}: loss {loss.Item()}, PyTorch {expected}");
            loss.Backward();
            AssertClose(FloatArray(o["grad_boxes"]), candidates.Boxes.Grad!.ToArray(), 1e-5f, $"{kind}: the boxes' gradient");
            AssertClose(FloatArray(o["grad_logits"]), candidates.ClassLogits.Grad!.ToArray(), 1e-5f, $"{kind}: the class logits' gradient");
            AssertClose(FloatArray(o["grad_objectness"]), candidates.Objectness!.Grad!.ToArray(), 1e-5f, $"{kind}: the objectness' gradient");
        }

        // No objects at all: only the objectness learns, and the other outputs stay in the graph with gradients of 0.
        using (var scope = new TensorScope())
        {
            var candidates = Candidates(gradients: true);
            DetectionObjective.Loss(candidates, [[], []], [[], []]).Backward();
            Check(candidates.Boxes.Grad!.ToArray().All(v => v == 0) && candidates.ClassLogits.Grad!.ToArray().All(v => v == 0) && candidates.Objectness!.Grad!.ToArray().All(v => v > 0),
                "images without objects teach the objectness alone");
        }

        using (var scope = new TensorScope())
        {
            // Auto without anchors is the predicted boxes; asking for anchors a head does not give, or of a matcher that reads predictions, is refused.
            var bare = Candidates(gradients: false, withAnchors: false);
            float auto = DetectionObjective.Loss(bare, truths, labels, new() { Matcher = BoxMatchers.Threshold }).Item();
            float asked = DetectionObjective.Loss(bare, truths, labels, new() { Matcher = BoxMatchers.Threshold, MatchOn = DetectionMatchBoxes.Predicted }).Item();
            Check(auto == asked, $"a head without anchors: {auto} by default, {asked} on the predicted boxes");
            ExpectRefusal<ArgumentException>(() => DetectionObjective.Loss(bare, truths, labels, new() { MatchOn = DetectionMatchBoxes.Anchors }), "gives its anchors", "anchors a head does not give");
            var full = Candidates(gradients: false);
            // The objectness balance follows the matcher too: the matched for task-aligned, the candidates for the others.
            foreach (string matcher in new[] { BoxMatchers.TaskAligned, BoxMatchers.Threshold })
            {
                float Balanced(ObjectnessBalance balance) => DetectionObjective.Loss(full, truths, labels, new() { Matcher = matcher, ObjectnessBalance = balance }).Item();
                var suits = matcher == BoxMatchers.TaskAligned ? ObjectnessBalance.Matched : ObjectnessBalance.Candidates;
                Check(Balanced(ObjectnessBalance.Auto) == Balanced(suits) && Balanced(ObjectnessBalance.Matched) != Balanced(ObjectnessBalance.Candidates), $"{matcher}: the objectness divided by the {suits}");
            }

            // Auto: the anchors for threshold matching, the predictions for a matcher that gives each truth a set number; what is asked for is done.
            float On(string matcher, DetectionMatchBoxes boxes) => DetectionObjective.Loss(full, truths, labels, new() { Matcher = matcher, MatchOn = boxes }).Item();
            Check(On(BoxMatchers.Threshold, DetectionMatchBoxes.Auto) == On(BoxMatchers.Threshold, DetectionMatchBoxes.Anchors)
                  && On(BoxMatchers.Threshold, DetectionMatchBoxes.Auto) != On(BoxMatchers.Threshold, DetectionMatchBoxes.Predicted), "iou-threshold matches the anchors by default");
            foreach (string matcher in new[] { BoxMatchers.TopK, BoxMatchers.TaskAligned })
            {
                Check(On(matcher, DetectionMatchBoxes.Auto) == On(matcher, DetectionMatchBoxes.Predicted) && On(matcher, DetectionMatchBoxes.Auto) != On(matcher, DetectionMatchBoxes.Anchors),
                    $"{matcher} matches the predictions by default");
            }

            ExpectRefusal<ArgumentException>(() => DetectionObjective.Loss(full with { Anchors = new float[4] }, truths, labels), "anchors [P, 4]", "anchors of another number");

            // An app's matcher sees the overlaps of the boxes it asks for (a vector at a time: the boxes' own IoU to the bit), the anchors, the truths and, when it reads them, the scores.
            var many = Enumerable.Range(0, 37).Select(i => new BoundingBox(i * 1.6f, i % 7 * 5.3f, 3 + i % 5 * 4.1f, 4 + i % 3 * 6.7f)).ToArray();
            BoxMatchRequest? seen = null;
            BoxMatchers.Register(new RequestMatcher("test-request", BoxMatchInputs.Scores, r =>
            {
                seen = r;
                var none = new int[r.Predictions];
                Array.Fill(none, BoxMatchers.Negative);
                return new BoxAssignment(none);
            }));
            try
            {
                foreach (bool onAnchors in new[] { true, false })
                {
                    DetectionObjective.Loss(full, [many, []], [[.. many.Select((_, i) => i % classes)], []], new() { Matcher = "test-request", MatchOn = onAnchors ? DetectionMatchBoxes.Auto : DetectionMatchBoxes.Predicted });
                    float[] overlaps = BoxMatching.IouMatrix(CornerBoxes(onAnchors ? anchors : predicted.AsSpan(0, 4 * p)), many), got = seen!.Quality.ToArray(), scores = seen.Scores.ToArray();
                    Check(Enumerable.Range(0, many.Length).All(g =>
                    {
                        var pairs = Enumerable.Range(0, p).Select(i => i * many.Length + g).ToArray();
                        return pairs.Any(i => overlaps[i] > 0) ? pairs.All(i => got[i] == overlaps[i]) : pairs.All(i => got[i] < 0);
                    }), $"the overlaps of {many.Length} truths with the {(onAnchors ? "anchors" : "predicted boxes")}");
                    Check(seen.Anchors.Length == 4 * p && seen.TruthBoxes.Length == 4 * many.Length && seen.Boxes.Span.SequenceEqual(onAnchors ? anchors : predicted.AsSpan(0, 4 * p))
                          && Enumerable.Range(0, p * many.Length).All(i => got[i] <= 0 ? scores[i] == 0
                              : MathF.Abs(scores[i] - Logistic(objectness[i / many.Length]) * Logistic(logits[i / many.Length * classes + i % many.Length % classes])) < 1e-5f), "the anchors, the truths and the scores");
                }
            }
            finally
            {
                BoxMatchers.Unregister("test-request");
            }
        }
    }
}
