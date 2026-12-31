// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;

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

    /// <summary>Matching by count ("top-k", "task-aligned"): the most predictions a truth is given (default 10).</summary>
    public int Candidates { get; init; } = 10;

    /// <summary>
    /// "top-k": a truth's predictions have at least this share of its best one's quality (default 0.5), or
    /// <see cref="PositiveThreshold"/> when that is less.
    /// </summary>
    public float QualityShare { get; init; } = 0.5f;

    /// <summary>"task-aligned": the power a of score^a · IoU^b, what a truth's predictions are ranked by (default 0.5).</summary>
    public float ScorePower { get; init; } = 0.5f;

    /// <summary>"task-aligned": the power b of score^a · IoU^b (default 6).</summary>
    public float OverlapPower { get; init; } = 6f;

    /// <summary>
    /// "task-aligned": only the predictions with their centre inside a truth are its candidates (the nearest ones added when
    /// there are too few), as the paper's: the centre of the anchor when the head gives its anchors, else of the predicted
    /// box (default true). False: every prediction that overlaps the truth, which can teach more of long flat objects but lets a
    /// small network's boxes be pulled across the image.
    /// </summary>
    public bool CenterInside { get; init; } = true;
}

/// <summary>What a box matcher reads besides a quality matrix (<see cref="IBoxMatcher.Reads"/>).</summary>
[Flags]
public enum BoxMatchInputs
{
    /// <summary>The quality matrix alone, of the anchors at rest when the head gives them, else of the predicted boxes.</summary>
    None = 0,

    /// <summary>The quality matrix is of the predicted boxes, also for a head that has anchors (unless the objective is told to match those).</summary>
    PredictedBoxes = 1,

    /// <summary>The probability each prediction gives each truth's class (<see cref="BoxMatchRequest.Scores"/>).</summary>
    Scores = 2,
}

/// <summary>
/// One image's predictions and true objects, as a box matcher gets them (<see cref="IBoxMatcher.Assign"/>). Its matrices are
/// the caller's: read them during the call, and copy what is kept.
/// </summary>
/// <param name="Quality">The quality of each pair, [predictions, truths] row-major, higher is better (an IoU, or a negated cost); -∞ forbids the pair.</param>
/// <param name="Predictions">The number of predictions.</param>
/// <param name="Truths">The number of truths.</param>
/// <param name="Options">The matcher's settings.</param>
public sealed record BoxMatchRequest(ReadOnlyMemory<float> Quality, int Predictions, int Truths, BoxMatchOptions Options)
{
    /// <summary>Each prediction's anchor (its box before the network moves it), corners [predictions, 4] row-major; empty when the head has none.</summary>
    public ReadOnlyMemory<float> Anchors { get; init; }

    /// <summary>The boxes the quality is of (the predicted ones, or the anchors), corners [predictions, 4] row-major; empty when the caller has only a quality matrix.</summary>
    public ReadOnlyMemory<float> Boxes { get; init; }

    /// <summary>The true boxes, corners [truths, 4] row-major; empty when the caller has only a quality matrix.</summary>
    public ReadOnlyMemory<float> TruthBoxes { get; init; }

    /// <summary>The probability each prediction gives each truth's class, [predictions, truths] row-major, for a matcher that reads them (<see cref="BoxMatchInputs.Scores"/>); else empty.</summary>
    public ReadOnlyMemory<float> Scores { get; init; }
}

/// <summary>A box matcher's answer for one image (<see cref="IBoxMatcher.Assign"/>).</summary>
/// <param name="Matches">For each prediction the index of its truth, <see cref="BoxMatchers.Negative"/> or <see cref="BoxMatchers.Ignored"/>.</param>
/// <param name="Targets">What each matched prediction's objectness learns, in [0, 1] (0 where nothing is matched); null: 1 for each. A head without an objectness learns the classes of its matches with 1.</param>
public sealed record BoxAssignment(int[] Matches, float[]? Targets = null);

/// <summary>
/// Assigns predictions (anchors, or a set predictor's outputs) to the true objects from a quality matrix
/// [predictions, truths] (row-major, higher is better: an IoU, or a negated cost), registered in <see cref="BoxMatchers"/>
/// under its <see cref="IKind.Name"/>. The result holds, for each prediction, the index of its truth,
/// <see cref="BoxMatchers.Negative"/> or <see cref="BoxMatchers.Ignored"/>. A quality of -∞ forbids the pair. A matcher that
/// needs more than the matrix (the anchors, the scores), or gives its matches targets of their own, implements
/// <see cref="Assign"/> too, which training calls.
/// </summary>
public interface IBoxMatcher : IKind
{
    /// <summary>What it reads besides the quality matrix (nothing by default).</summary>
    BoxMatchInputs Reads => BoxMatchInputs.None;

    /// <summary>The assignment of <paramref name="request"/>'s predictions; by default <see cref="Match"/> on its quality matrix, every match learning a confidence of 1.</summary>
    BoxAssignment Assign(BoxMatchRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        return new BoxAssignment(Match(request.Quality, request.Predictions, request.Truths, request.Options));
    }

    /// <summary>The assignment of each of <paramref name="predictions"/> predictions to one of <paramref name="truths"/> truths (or none).</summary>
    int[] Match(ReadOnlyMemory<float> quality, int predictions, int truths, BoxMatchOptions options);
}

/// <summary>
/// The box matchers, by name. The library's: "iou-threshold" (each prediction to its best truth when the quality passes
/// <see cref="BoxMatchOptions.PositiveThreshold"/>, a negative below <see cref="BoxMatchOptions.NegativeThreshold"/>,
/// ignored between; torchvision's <c>Matcher</c>), "top-k" (each truth its best <see cref="BoxMatchOptions.Candidates"/>
/// predictions), "task-aligned" (each truth the predictions best in score and overlap together: TOOD, Feng et al. 2021,
/// arXiv:2108.07755) and "hungarian" (one to one, the largest total quality, by the Hungarian algorithm in O(n³): set
/// prediction). Build quality matrices with <c>BoxMatching</c> (Idrak.Vision). Register another under a new name, or under a
/// library name to replace it: the library's stays behind it until <see cref="Unregister"/>.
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

    /// <summary>"top-k": each truth its best predictions, a set number of them.</summary>
    public const string TopK = "top-k";

    /// <summary>"task-aligned": each truth the predictions best in score and overlap together.</summary>
    public const string TaskAligned = "task-aligned";

    private static readonly KindTable<IBoxMatcher> Registry = BuiltIn();

    private static KindTable<IBoxMatcher> BuiltIn()
    {
        var table = new KindTable<IBoxMatcher>(nameof(BoxMatchers), "Box matcher", "add it with BoxMatchers.Register", Guard, StringComparer.OrdinalIgnoreCase);
        table.RegisterDefault(new Matcher(Threshold, "each prediction to its best truth above the positive threshold, a negative below the negative one, ignored between",
            BoxMatching.MatchByThreshold));
        table.RegisterDefault(new Matcher(TopK, "each truth its best predictions, a set number of them; the others negatives, or ignored above the negative threshold", BoxMatching.MatchTopK,
            BoxMatchInputs.PredictedBoxes));
        table.RegisterDefault(new Matcher(TaskAligned, "each truth the predictions best in score and overlap together, their confidence learning how good they are",
            BoxMatching.MatchAligned, BoxMatchInputs.PredictedBoxes | BoxMatchInputs.Scores, BoxMatching.AssignAligned));
        table.RegisterDefault(new Matcher(Hungarian, "one to one, the largest total quality (the Hungarian algorithm)", BoxMatching.MatchOneToOne, BoxMatchInputs.PredictedBoxes));
        return table;
    }

    /// <summary>Registers <paramref name="matcher"/> under its name; under a library name it replaces the library's, which stays behind it (see <see cref="SetPolicy"/>).</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]   // the caller is the registering assembly (its Origin)
    public static void Register(IBoxMatcher matcher) => Registry.Register(matcher, System.Reflection.Assembly.GetCallingAssembly());

    /// <summary>Removes the app's matcher <paramref name="name"/> (a library name gets the library's back); false when the app registered none.</summary>
    public static bool Unregister(string name) => Registry.Unregister(name);

    /// <summary>The registered matcher names.</summary>
    public static IReadOnlyCollection<string> Names => Registry.Names;

    /// <summary>The matcher <paramref name="name"/>; an app's, guarded by its <see cref="SetPolicy">policy</see>.</summary>
    /// <exception cref="NotSupportedException">None is registered under that name: the message names those that are.</exception>
    public static IBoxMatcher Get(ReadOnlySpan<char> name) => Registry.TryGet(name, out var matcher) ? matcher
        : throw new NotSupportedException($"No box matcher '{name}' is registered ({string.Join(", ", Registry.Names)}); add it with BoxMatchers.Register.");

    /// <summary>The library's matcher <paramref name="name"/>, whatever an app registered over it; null when the library has none.</summary>
    public static IBoxMatcher? Default(string name) => Registry.Default(name);

    /// <summary>Who registered the matcher <paramref name="name"/>: <see cref="Overrides.Library"/> or the app's assembly; null when none is.</summary>
    public static string? Origin(string name) => Registry.Origin(name);

    /// <summary>
    /// What happens when the app's matcher <paramref name="name"/> fails (<see cref="SlotPolicy.Throw"/> unless set;
    /// <see cref="SlotPolicy.FallBack"/> retries on the library's), or whether it only runs beside the library's
    /// (<see cref="SlotPolicy.Shadow"/>: the library's answers, the assignments are compared).
    /// </summary>
    public static void SetPolicy(string name, SlotPolicy policy, double shadowRate = Slot.DefaultShadowRate) => Registry.SetPolicy(name, policy, shadowRate);

    /// <summary>Matches with the matcher <paramref name="name"/>, checking the matrix's size and the answer's.</summary>
    public static int[] Match(string name, ReadOnlyMemory<float> quality, int predictions, int truths, BoxMatchOptions? options = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(predictions);
        ArgumentOutOfRangeException.ThrowIfNegative(truths);
        if (quality.Length != (long)predictions * truths)
        {
            throw new ArgumentException($"{quality.Length} qualities are not {predictions} predictions x {truths} truths.", nameof(quality));
        }

        var matches = Get(name).Match(quality, predictions, truths, options ?? new());
        if (matches.Length != predictions || matches.Any(m => m < Ignored || m >= truths))
        {
            throw new InvalidOperationException($"The box matcher '{name}' gave {matches.Length} assignments for {predictions} predictions, or one outside [{Ignored}, {truths}).");
        }

        return matches;
    }

    /// <summary>The matcher <paramref name="name"/>'s assignment of <paramref name="request"/>, checking the matrices' sizes and the answer's.</summary>
    /// <exception cref="ArgumentException">A matrix of the request is not of its size, or the matcher reads scores and the request has none.</exception>
    public static BoxAssignment Assign(string name, BoxMatchRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        return Assign(Get(name), request);
    }

    // The checked assignment of a matcher already looked up (a training step matches many images).
    internal static BoxAssignment Assign(IBoxMatcher matcher, BoxMatchRequest request)
    {
        int predictions = request.Predictions, truths = request.Truths;
        long pairs = (long)predictions * truths;
        if (predictions < 0 || truths < 0 || request.Quality.Length != pairs || !request.Scores.IsEmpty && request.Scores.Length != pairs
            || !request.Anchors.IsEmpty && request.Anchors.Length != 4L * predictions || !request.Boxes.IsEmpty && request.Boxes.Length != 4L * predictions
            || !request.TruthBoxes.IsEmpty && request.TruthBoxes.Length != 4L * truths)
        {
            throw new ArgumentException($"{predictions} predictions and {truths} truths take a quality (and scores) for each pair and 4 corners a box, not {request.Quality.Length} qualities, "
                + $"{request.Scores.Length} scores, {request.Anchors.Length} anchor corners, {request.Boxes.Length} box corners and {request.TruthBoxes.Length} truth corners.", nameof(request));
        }

        if (pairs > 0 && request.Scores.IsEmpty && (matcher.Reads & BoxMatchInputs.Scores) != 0)
        {
            throw new ArgumentException($"The box matcher '{matcher.Name}' reads the scores of the truths' classes, and the request has none.", nameof(request));
        }

        var answer = matcher.Assign(request);
        var matches = answer.Matches;
        bool valid = matches.Length == predictions && (answer.Targets is null || answer.Targets.Length == predictions);
        for (int i = 0; i < matches.Length && valid; i++)
        {
            valid = matches[i] >= Ignored && matches[i] < truths;
        }

        return valid ? answer : throw new InvalidOperationException(
            $"The box matcher '{matcher.Name}' gave {matches.Length} assignments and {answer.Targets?.Length ?? predictions} targets for {predictions} predictions, or an assignment outside [{Ignored}, {truths}).");
    }

    private static IBoxMatcher Guard(Slot slot, IBoxMatcher app, IBoxMatcher library) => new Matcher(app.Name, app.Summary, (quality, predictions, truths, options) =>
        slot.Call(() => app.Match(quality, predictions, truths, options), () => library.Match(quality, predictions, truths, options), (a, b) => Comparisons.Difference(a, b)),
        app.Reads | library.Reads, request => slot.Call(() => app.Assign(request), () => library.Assign(request), (a, b) => Comparisons.Difference(a.Matches, b.Matches)));

    // A matcher as a function (of the quality matrix, or of the whole request).
    private sealed class Matcher(string name, string summary, Func<ReadOnlyMemory<float>, int, int, BoxMatchOptions, int[]> match, BoxMatchInputs reads = BoxMatchInputs.None,
        Func<BoxMatchRequest, BoxAssignment>? assign = null) : IBoxMatcher
    {
        public BoxMatchInputs Reads => reads;

        public BoxAssignment Assign(BoxMatchRequest request) => assign?.Invoke(request) ?? new BoxAssignment(match(request.Quality, request.Predictions, request.Truths, request.Options));

        public string Name => name;

        public string Summary => summary;

        public int[] Match(ReadOnlyMemory<float> quality, int predictions, int truths, BoxMatchOptions options) => match(quality, predictions, truths, options);
    }
}
