// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Runtime.InteropServices;
using Idrak.Abstraction.Diagnostics;

namespace Idrak.Generation;

/// <summary>The settings of a <see cref="BeamSearch"/>.</summary>
public sealed record BeamOptions
{
    /// <summary>Beams kept at every step (1: greedy, the most likely token each step).</summary>
    public int Beams { get; init; } = 4;

    /// <summary>
    /// The exponent a finished hypothesis's log-probability sum is divided by its length to the power of (1: the mean
    /// log-probability; 0: the sum, favouring short answers; above 1: longer ones), as transformers' length_penalty.
    /// </summary>
    public float LengthPenalty { get; init; } = 1f;

    /// <summary>New tokens at most.</summary>
    public int MaxTokens { get; init; } = 448;

    /// <summary>New tokens at least: the end token is not chosen before this many (transformers' min_new_tokens).</summary>
    public int MinTokens { get; init; }

    /// <summary>
    /// Stop as soon as <see cref="Beams"/> hypotheses have ended (true, transformers' early_stopping); otherwise go on
    /// while a live beam could still beat the worst finished one.
    /// </summary>
    public bool EarlyStopping { get; init; } = true;

    /// <summary>An n-gram size no sequence may repeat (0: none), over the prompt and the generated tokens.</summary>
    public int NoRepeatNgram { get; init; }

    /// <summary>The token that ends a hypothesis, or -1 for none (every beam runs to <see cref="MaxTokens"/>).</summary>
    public int EndToken { get; init; } = -1;

    /// <summary>Tokens never chosen, at any step.</summary>
    public IReadOnlyList<int> SuppressTokens { get; init; } = [];

    /// <summary>Tokens never chosen at the first step.</summary>
    public IReadOnlyList<int> BeginSuppressTokens { get; init; } = [];

    /// <summary>
    /// Whether <see cref="BeamSearch.Decode"/> chooses each step's candidates where the logits are (true, the default): the
    /// log-softmax and each row's best 2·beams tokens (and one more for each token the row may not take that step) are
    /// found on the decoder's device (<c>Tensor.LogSoftmaxTopK</c>) and only those are read back, not beams × vocabulary
    /// logits. False reads every row back and chooses on the host. A <see cref="LogitsFilter"/> changes whole rows, so
    /// with one the rows are always read back. The CPU chooses the same tokens with the same scores either way; a CUDA, Vulkan or HIP device's
    /// log-softmax sums in float32 where the host sums in double, so its scores may differ by float rounding.
    /// </summary>
    public bool SelectOnDevice { get; init; } = true;
}

/// <summary>
/// Changes one row's logits before the next token is chosen (a family's rules, such as which tokens may follow which):
/// <paramref name="step"/> counts the generated tokens so far (0 at the first), <paramref name="generated"/> are the
/// row's generated tokens, <paramref name="logits"/> its scores over the vocabulary (set one to -∞ to forbid it).
/// </summary>
public delegate void LogitsFilter(int step, ReadOnlySpan<int> generated, Span<float> logits);

/// <summary>One answer of a <see cref="BeamSearch"/>.</summary>
/// <param name="Tokens">The generated tokens (the end token, when reached, not among them).</param>
/// <param name="Score">The log-probability sum divided by the length to the power of <see cref="BeamOptions.LengthPenalty"/> (the hypotheses are ranked by it).</param>
/// <param name="LogProb">The log-probability sum of the tokens (the end token's included when reached).</param>
public sealed record BeamHypothesis(IReadOnlyList<int> Tokens, float Score, float LogProb)
{
    /// <summary>
    /// Each of <see cref="Tokens"/>' log-probability as it was chosen (its row's log-softmax at that token, before the
    /// rules forbade others), one a token in order; the end token's, part of <see cref="LogProb"/> when reached, not among
    /// them. Null where the hypothesis was made without them.
    /// </summary>
    public IReadOnlyList<float>? TokenLogProbs { get; init; }
}

/// <summary>
/// Beam search over any decoder that runs step by step on a <see cref="DecodingContext"/> (a text decoder, an
/// encoder-decoder's decoder with its memory set): the <see cref="BeamOptions.Beams"/> most likely continuations are kept
/// at every step as transformers' beam search keeps them (each step's 2·beams best candidates over beams × vocabulary,
/// a hypothesis ending when the end token is among the first beams of them, the search done by
/// <see cref="BeamOptions.EarlyStopping"/>), the key/value caches' rows reordered to the beams kept
/// (<see cref="DecodingContext.ReorderRows"/>, any cache format). Each step's candidates are chosen on the decoder's
/// device and only they are read back (<see cref="BeamOptions.SelectOnDevice"/>; beams × (2·beams + the tokens a row may
/// not take) values and tokens), or, with a <see cref="LogitsFilter"/> or that setting off, the logits are read back once
/// (beams × vocabulary floats) for the candidates and the filters. A beam of 1 is greedy decoding.
/// </summary>
/// <example>
/// <code>
/// using var context = new DecodingContext(device, batch: 4, capacity: 448) { LastPositionOnly = true };
/// foreach (var cross in decoder.Descendants().OfType&lt;CrossAttention&gt;()) cross.SetMemory(encoded, context);
/// var best = BeamSearch.Decode((ids, ctx) => decoder.ForwardCached(ids, ctx), context, prompt, new BeamOptions { Beams = 4, EndToken = eos })[0];
/// </code>
/// </example>
public static class BeamSearch
{
    /// <summary>
    /// Decodes from <paramref name="prompt"/> with <paramref name="step"/> (the decoder's cached pass: ids [beams, steps] →
    /// logits [beams, 1, vocabulary] or [beams, vocabulary]) on <paramref name="context"/>, whose batch is the beams; the
    /// context is reset first. The hypotheses, best first (as many as finished or live, at most the beams).
    /// </summary>
    /// <param name="step">The decoder's step.</param>
    /// <param name="context">The decoding context (batch = <see cref="BeamOptions.Beams"/>; a memory set on it stays).</param>
    /// <param name="prompt">The tokens every beam starts from (at least one).</param>
    /// <param name="options">The search's settings.</param>
    /// <param name="filter">A rule applied to each row's logits before the choice, or null.</param>
    /// <param name="cancellationToken">Stops the search; what was decoded so far is returned.</param>
    /// <exception cref="ArgumentException">The context's batch is not the beams, or the prompt is empty.</exception>
    public static IReadOnlyList<BeamHypothesis> Decode(Func<Tensor, DecodingContext, Tensor> step, DecodingContext context, IReadOnlyList<int> prompt, BeamOptions options,
        LogitsFilter? filter = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(step);
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(prompt);
        ArgumentNullException.ThrowIfNull(options);
        int beams = options.Beams;
        if (beams <= 0 || context.Batch != beams)
        {
            throw new ArgumentException($"The context decodes {context.Batch} rows; the search keeps {beams} beams (make the context with batch = Beams).");
        }

        if (prompt.Count == 0)
        {
            throw new ArgumentException("The prompt holds at least one token.", nameof(prompt));
        }

        if (options.MaxTokens <= 0)
        {
            return [];
        }

        var device = context.Device;
        var sequences = new List<int>[beams];
        var tokenLogProbs = new List<float>[beams];                            // each beam's tokens' log-probabilities, as chosen
        var scores = new double[beams];
        for (int b = 0; b < beams; b++)
        {
            sequences[b] = new List<int>(options.MaxTokens);
            tokenLogProbs[b] = new List<float>(options.MaxTokens);
            scores[b] = b == 0 ? 0 : double.NegativeInfinity;                  // one live beam at the start (transformers' -1e9)
        }

        var finished = new List<(List<int> Tokens, List<float> LogProbs, double Score, double LogProb)>();
        var next = new (int Beam, int Token, double Score)[beams];
        var nextRank = new int[beams];
        var sources = new int[beams];
        var ids = new float[beams];
        context.Reset();

        // The prompt on every row (the logits of its last position).
        var promptIds = new float[beams * prompt.Count];
        for (int b = 0; b < beams; b++)
        {
            for (int i = 0; i < prompt.Count; i++)
            {
                promptIds[b * prompt.Count + i] = prompt[i];
            }
        }

        int vocabulary = 0;
        float[]? logits = null;
        bool onDevice = options.SelectOnDevice && filter is null;
        var picks = onDevice ? new Picks(beams) : null;
        try
        {
            long prefillStart = Telemetry.StartStage();
            if (picks is not null)
            {
                picks.Ban(0, prompt, sequences, scores, options);
                picks.Read(step, context, promptIds, [beams, prompt.Count], ref vocabulary);
            }
            else
            {
                logits = Logits(step, context, promptIds, [beams, prompt.Count], beams, ref vocabulary);
            }

            Telemetry.InferenceStage(InferenceStageKind.Prefill, device, prefillStart, prompt.Count);
            long decodeStart = Telemetry.StartStage();
            int produced = 0;
            bool done = false;
            for (int s = 0; s < options.MaxTokens && !done && !cancellationToken.IsCancellationRequested; s++)
            {
                // Each live beam's candidates (its score plus each token's log-probability), the best 2·beams of all.
                var candidates = new List<(int Beam, int Token, double Score)>(2 * beams * beams);
                for (int b = 0; b < beams; b++)
                {
                    if (double.IsNegativeInfinity(scores[b]))
                    {
                        continue;
                    }

                    if (picks is not null)
                    {
                        picks.Candidates(b, scores[b], 2 * beams, candidates);
                        continue;
                    }

                    var row = logits!.AsSpan(b * vocabulary, vocabulary);
                    Filter(row, s, prompt, sequences[b], options, filter);
                    TopCandidates(row, b, scores[b], 2 * beams, candidates);
                }

                candidates.Sort((x, y) => y.Score != x.Score ? y.Score.CompareTo(x.Score) : x.Beam != y.Beam ? x.Beam.CompareTo(y.Beam) : x.Token.CompareTo(y.Token));
                int kept = 0;
                for (int rank = 0; rank < candidates.Count && kept < beams; rank++)
                {
                    var (beam, token, score) = candidates[rank];
                    if (token == options.EndToken)
                    {
                        if (rank < beams)                                      // a hypothesis ends only from the first beams
                        {
                            AddFinished(finished, [.. sequences[beam]], [.. tokenLogProbs[beam]], score, s + 1, options.LengthPenalty, beams);
                        }

                        continue;
                    }

                    nextRank[kept] = rank;
                    next[kept++] = (beam, token, score);
                }

                if (kept == 0)
                {
                    done = true;                                                   // every candidate ended
                    break;
                }

                produced = s + 1;
                done = finished.Count >= beams && (options.EarlyStopping || Finished(finished, candidates[0].Score, s + 1, options.LengthPenalty));
                if (done || s + 1 == options.MaxTokens)
                {
                    // The live beams as they stand at the last step, those among the first beams of the candidates (transformers
                    // finalises only those when the length runs out).
                    if (!done)
                    {
                        for (int k = 0; k < kept && nextRank[k] < beams; k++)
                        {
                            var (beam, token, score) = next[k];
                            AddFinished(finished, new List<int>(sequences[beam]) { token }, new List<float>(tokenLogProbs[beam]) { (float)(score - scores[beam]) }, score, s + 1,
                                options.LengthPenalty, beams);
                        }
                    }

                    break;
                }

                // The beams kept: their sequences, their tokens' log-probabilities (the candidate's score less its beam's),
                // scores and cache rows (a source row may be taken by several).
                var previous = (List<int>[])sequences.Clone();
                var previousLogProbs = (List<float>[])tokenLogProbs.Clone();
                var previousScores = (double[])scores.Clone();
                for (int k = 0; k < beams; k++)
                {
                    var (beam, token, score) = k < kept ? next[k] : (next[0].Beam, next[0].Token, double.NegativeInfinity);
                    sources[k] = beam;
                    sequences[k] = new List<int>(previous[beam]) { token };
                    tokenLogProbs[k] = new List<float>(previousLogProbs[beam]) { (float)(score - previousScores[beam]) };
                    scores[k] = score;
                    ids[k] = token;
                }

                context.ReorderRows(sources);
                if (picks is not null)
                {
                    picks.Ban(s + 1, prompt, sequences, scores, options);
                    picks.Read(step, context, ids, [beams, 1], ref vocabulary);
                }
                else
                {
                    ArrayPool<float>.Shared.Return(logits!);
                    logits = null;
                    logits = Logits(step, context, ids, [beams, 1], beams, ref vocabulary);
                }
            }

            Telemetry.InferenceStage(InferenceStageKind.DecodeChunk, device, decodeStart, produced);
        }
        finally
        {
            if (logits is not null)
            {
                ArrayPool<float>.Shared.Return(logits);
            }
        }

        if (finished.Count == 0)
        {
            // Stopped before any step: the live beams as they are.
            for (int b = 0; b < beams; b++)
            {
                if (!double.IsNegativeInfinity(scores[b]) && sequences[b].Count > 0)
                {
                    AddFinished(finished, sequences[b], tokenLogProbs[b], scores[b], sequences[b].Count, options.LengthPenalty, beams);
                }
            }
        }

        finished.Sort((x, y) => y.Score.CompareTo(x.Score));
        return [.. finished.Select(f => new BeamHypothesis(f.Tokens, (float)f.Score, (float)f.LogProb) { TokenLogProbs = f.LogProbs })];
    }

    /// <summary>
    /// Samples <see cref="BeamOptions.Beams"/> continuations of <paramref name="prompt"/> at once (each row its own
    /// sample, OpenAI Whisper's <c>best_of</c>): at every step each live row's token is drawn from the softmax of its
    /// filtered log-probabilities divided by <paramref name="temperature"/>, the same filters as the search (suppressed
    /// tokens, the least length, the n-gram rule, <paramref name="filter"/>); a row ends at the end token. The
    /// hypotheses best first, ranked like the search's (the log-probability sum, of the untempered distribution, over
    /// the length to the power of <see cref="BeamOptions.LengthPenalty"/>). The same <paramref name="random"/> state
    /// gives the same samples.
    /// </summary>
    /// <param name="step">The decoder's step (ids [rows, steps] → logits [rows, 1, vocabulary] or [rows, vocabulary]).</param>
    /// <param name="context">The decoding context (batch = <see cref="BeamOptions.Beams"/>; a memory set on it stays).</param>
    /// <param name="prompt">The tokens every row starts from (at least one).</param>
    /// <param name="options">The rows (Beams), the length bounds, the end token and the suppressions.</param>
    /// <param name="temperature">Above 0: how flat the distribution drawn from is.</param>
    /// <param name="random">The source of the draws.</param>
    /// <param name="filter">A rule applied to each row's logits before the draw, or null.</param>
    /// <param name="cancellationToken">Stops the sampling; what was decoded so far is returned.</param>
    /// <exception cref="ArgumentException">The context's batch is not the rows, the prompt is empty, or the temperature is not above 0.</exception>
    public static IReadOnlyList<BeamHypothesis> Sample(Func<Tensor, DecodingContext, Tensor> step, DecodingContext context, IReadOnlyList<int> prompt, BeamOptions options,
        float temperature, Random random, LogitsFilter? filter = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(step);
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(prompt);
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(random);
        int rows = options.Beams;
        if (rows <= 0 || context.Batch != rows)
        {
            throw new ArgumentException($"The context decodes {context.Batch} rows; the sampling draws {rows} (make the context with batch = Beams).");
        }

        if (prompt.Count == 0)
        {
            throw new ArgumentException("The prompt holds at least one token.", nameof(prompt));
        }

        if (!(temperature > 0f) || !float.IsFinite(temperature))
        {
            throw new ArgumentException($"Sampling needs a temperature above 0, not {temperature}; a temperature of 0 is Decode's greedy or beam search.", nameof(temperature));
        }

        var sequences = new List<int>[rows];
        var tokenLogProbs = new List<float>[rows];                             // each row's tokens' log-probabilities, as drawn
        var logProbs = new double[rows];
        var live = new bool[rows];
        for (int r = 0; r < rows; r++)
        {
            sequences[r] = new List<int>(Math.Max(0, options.MaxTokens));
            tokenLogProbs[r] = new List<float>(Math.Max(0, options.MaxTokens));
            live[r] = true;
        }

        var results = new List<(List<int> Tokens, List<float> LogProbs, double LogProb, int Length)>(rows);
        if (options.MaxTokens <= 0)
        {
            return [];
        }

        var promptIds = new float[rows * prompt.Count];
        for (int r = 0; r < rows; r++)
        {
            for (int i = 0; i < prompt.Count; i++)
            {
                promptIds[r * prompt.Count + i] = prompt[i];
            }
        }

        var ids = new float[rows];
        int vocabulary = 0;
        float[]? logits = null;
        context.Reset();
        try
        {
            logits = Logits(step, context, promptIds, [rows, prompt.Count], rows, ref vocabulary);
            for (int s = 0; s < options.MaxTokens && !cancellationToken.IsCancellationRequested; s++)
            {
                int alive = 0;
                for (int r = 0; r < rows; r++)
                {
                    if (!live[r])
                    {
                        ids[r] = options.EndToken >= 0 ? options.EndToken : 0;    // a finished row's input: read, not kept
                        continue;
                    }

                    var row = logits.AsSpan(r * vocabulary, vocabulary);
                    Filter(row, s, prompt, sequences[r], options, filter);
                    int token = Draw(row, temperature, random);
                    if (token < 0)
                    {
                        live[r] = false;                                           // every token forbidden: the row ends here
                        results.Add((sequences[r], tokenLogProbs[r], logProbs[r], Math.Max(1, sequences[r].Count)));
                        continue;
                    }

                    logProbs[r] += row[token];
                    if (token == options.EndToken)
                    {
                        live[r] = false;
                        results.Add((sequences[r], tokenLogProbs[r], logProbs[r], s + 1));
                        continue;
                    }

                    sequences[r].Add(token);
                    tokenLogProbs[r].Add(row[token]);
                    ids[r] = token;
                    alive++;
                }

                if (alive == 0)
                {
                    break;
                }

                if (s + 1 == options.MaxTokens)
                {
                    break;
                }

                ArrayPool<float>.Shared.Return(logits);
                logits = null;
                logits = Logits(step, context, ids, [rows, 1], rows, ref vocabulary);
            }
        }
        finally
        {
            if (logits is not null)
            {
                ArrayPool<float>.Shared.Return(logits);
            }
        }

        for (int r = 0; r < rows; r++)
        {
            if (live[r] && sequences[r].Count > 0)
            {
                results.Add((sequences[r], tokenLogProbs[r], logProbs[r], sequences[r].Count)); // ran out of length or was cancelled
            }
        }

        return [.. results.Select(x => new BeamHypothesis(x.Tokens, (float)(x.LogProb / PortableMath.Pow(x.Length, options.LengthPenalty)), (float)x.LogProb) { TokenLogProbs = x.LogProbs })
            .OrderByDescending(h => h.Score)];
    }

    // One token drawn from softmax(row / temperature) over the row's finite entries (log-probabilities), in double; -1
    // when none is finite.
    private static int Draw(ReadOnlySpan<float> row, float temperature, Random random)
    {
        double max = double.NegativeInfinity;
        foreach (float x in row)
        {
            if (!float.IsNegativeInfinity(x) && !float.IsNaN(x))
            {
                max = Math.Max(max, x / (double)temperature);
            }
        }

        if (double.IsNegativeInfinity(max))
        {
            return -1;
        }

        double sum = 0;
        foreach (float x in row)
        {
            if (!float.IsNegativeInfinity(x) && !float.IsNaN(x))
            {
                sum += PortableMath.Exp(x / (double)temperature - max);
            }
        }

        double target = random.NextDouble() * sum, running = 0;
        int last = -1;
        for (int t = 0; t < row.Length; t++)
        {
            float x = row[t];
            if (float.IsNegativeInfinity(x) || float.IsNaN(x))
            {
                continue;
            }

            last = t;
            running += PortableMath.Exp(x / (double)temperature - max);
            if (running > target)
            {
                return t;
            }
        }

        return last;                                                            // the rounding of the last sum
    }

    // The step's logits of every row read back into a pooled buffer (returned by the caller), the step's tensors freed.
    private static float[] Logits(Func<Tensor, DecodingContext, Tensor> step, DecodingContext context, float[] ids, int[] shape, int beams, ref int vocabulary)
    {
        using var noGrad = Autograd.NoGrad();
        using var scope = new TensorScope();
        using var input = TokenIds.Of(ids, shape, context.Device);
        var output = step(input, context);
        int v = output.Shape[^1];
        if (output.Size != beams * v)
        {
            throw new InvalidOperationException($"The step gave {Tensor.FormatShape(output.Shape)}; the search reads one row of logits per beam ([{beams}, vocabulary]).");
        }

        vocabulary = v;
        var values = ArrayPool<float>.Shared.Rent(beams * v);
        try
        {
            output.CopyTo(values.AsSpan(0, beams * v));
            return values;
        }
        catch
        {
            ArrayPool<float>.Shared.Return(values);
            throw;
        }
    }

    // Each row's candidates chosen on the device (Tensor.LogSoftmaxTopK) and read back alone: the 2·beams best
    // log-probabilities of every row and as many more as the tokens the row may not take this step (suppressed, the end
    // token before the least length, a repeated n-gram), so dropping those on the host leaves exactly the 2·beams best
    // the filtered row has, in the order the host's choice gives them.
    private sealed class Picks(int beams)
    {
        // Ids past this are looked for in a row's list instead of being marked (a user's suppression of an id far past any
        // vocabulary grows no array).
        private const int MarkedIds = 1 << 22;

        // The tokens each live row may not take this step, each once, in the order the rules give them (a list a row: its
        // count sizes the device's top-k).
        private readonly List<int>[] _banned = [.. Enumerable.Range(0, beams).Select(_ => new List<int>())];

        // Marks by token id: one row's banned tokens at a time, cleared after (Ban's each-once, Candidates' check); grown to
        // the largest id marked.
        private bool[] _marked = [];
        private float[] _values = [];
        private int[] _tokens = [];
        private int _k;

        // The tokens each live row may not take at `step` (the same rules Filter applies to a row read back).
        public void Ban(int step, IReadOnlyList<int> prompt, List<int>[] sequences, double[] scores, BeamOptions options)
        {
            for (int b = 0; b < beams; b++)
            {
                var banned = _banned[b];
                banned.Clear();
                if (double.IsNegativeInfinity(scores[b]))
                {
                    continue;
                }

                foreach (int token in options.SuppressTokens)
                {
                    Add(banned, token);
                }

                if (step == 0)
                {
                    foreach (int token in options.BeginSuppressTokens)
                    {
                        Add(banned, token);
                    }
                }

                if (step < options.MinTokens && options.EndToken >= 0)
                {
                    Add(banned, options.EndToken);
                }

                if (options.NoRepeatNgram > 0)
                {
                    RepeatedNgramEnds(prompt, sequences[b], options.NoRepeatNgram, banned);
                }

                Mark(banned, false);
            }
        }

        // `token` into the row's list once (marked while the row's list is made).
        private void Add(List<int> banned, int token)
        {
            if ((uint)token < MarkedIds)
            {
                if (token >= _marked.Length)
                {
                    Array.Resize(ref _marked, Math.Max(token + 1, Math.Min(MarkedIds, Math.Max(256, 2 * _marked.Length))));
                }

                if (_marked[token])
                {
                    return;
                }

                _marked[token] = true;
            }
            else if (banned.Contains(token))
            {
                return;
            }

            banned.Add(token);
        }

        // The row's tokens marked (or cleared) by id.
        private void Mark(List<int> banned, bool value)
        {
            foreach (int token in banned)
            {
                if ((uint)token < (uint)_marked.Length)
                {
                    _marked[token] = value;
                }
            }
        }

        // Whether `token` is among the row's (its tokens marked now).
        private bool Banned(List<int> banned, int token) =>
            (uint)token < (uint)_marked.Length ? _marked[token] : (uint)token >= MarkedIds && banned.Contains(token);

        // The tokens that would complete an n-gram the sequence (prompt and generated) already holds, into the row's list.
        private void RepeatedNgramEnds(IReadOnlyList<int> prompt, List<int> generated, int n, List<int> banned)
        {
            int length = prompt.Count + generated.Count;
            if (length < n)
            {
                return;
            }

            int At(int i) => i < prompt.Count ? prompt[i] : generated[i - prompt.Count];
            for (int start = 0; start + n <= length; start++)
            {
                bool same = true;
                for (int j = 0; j < n - 1 && same; j++)
                {
                    same = At(start + j) == At(length - (n - 1) + j);
                }

                if (same)
                {
                    Add(banned, At(start + n - 1));
                }
            }
        }

        // The step's logits [beams, (1,) vocabulary] → each row's best k = 2·beams + its most banned tokens, read back.
        public void Read(Func<Tensor, DecodingContext, Tensor> step, DecodingContext context, float[] ids, int[] shape, ref int vocabulary)
        {
            using var noGrad = Autograd.NoGrad();
            using var scope = new TensorScope();
            using var input = TokenIds.Of(ids, shape, context.Device);
            var output = step(input, context);
            int v = output.Shape[^1];
            if (output.Size != beams * v)
            {
                throw new InvalidOperationException($"The step gave {Tensor.FormatShape(output.Shape)}; the search reads one row of logits per beam ([{beams}, vocabulary]).");
            }

            vocabulary = v;
            int most = 0;
            foreach (var banned in _banned)
            {
                most = Math.Max(most, banned.Count);
            }

            _k = Math.Min(v, 2 * beams + most);
            var (values, tokens) = output.Reshape(beams, v).LogSoftmaxTopK(_k);
            if (_values.Length != beams * _k)
            {
                (_values, _tokens) = (new float[beams * _k], new int[beams * _k]);
            }

            values.CopyTo(_values);
            tokens.CopyTo(MemoryMarshal.Cast<int, float>(_tokens.AsSpan()));   // int32 words (Types.I32), copied as they are
        }

        // Row b's `count` best tokens the row may take, added to the candidates with the beam's score plus their log-probability.
        public void Candidates(int b, double score, int count, List<(int Beam, int Token, double Score)> candidates)
        {
            var banned = _banned[b];
            Mark(banned, true);
            try
            {
                int added = 0;
                for (int j = 0; j < _k && added < count; j++)
                {
                    int token = _tokens[b * _k + j];
                    float value = _values[b * _k + j];
                    if (token < 0 || float.IsNegativeInfinity(value) || float.IsNaN(value))
                    {
                        break;
                    }

                    if (Banned(banned, token))
                    {
                        continue;
                    }

                    candidates.Add((b, token, score + value));
                    added++;
                }
            }
            finally
            {
                Mark(banned, false);
            }
        }
    }

    // Log-softmax of the row in place, then the suppressions, the least length, the n-gram rule and the caller's filter on
    // the log-probabilities (as transformers' beam search applies its processors: what they forbid is not renormalized away).
    private static void Filter(Span<float> row, int step, IReadOnlyList<int> prompt, List<int> generated, BeamOptions options, LogitsFilter? filter)
    {
        LogSoftmax(row);
        foreach (int token in options.SuppressTokens)
        {
            if ((uint)token < (uint)row.Length)
            {
                row[token] = float.NegativeInfinity;
            }
        }

        if (step == 0)
        {
            foreach (int token in options.BeginSuppressTokens)
            {
                if ((uint)token < (uint)row.Length)
                {
                    row[token] = float.NegativeInfinity;
                }
            }
        }

        if (step < options.MinTokens && (uint)options.EndToken < (uint)row.Length)
        {
            row[options.EndToken] = float.NegativeInfinity;
        }

        if (options.NoRepeatNgram > 0)
        {
            BanRepeatedNgrams(row, prompt, generated, options.NoRepeatNgram);
        }

        filter?.Invoke(step, System.Runtime.InteropServices.CollectionsMarshal.AsSpan(generated), row);
    }

    // log-softmax: the max and the sum of exponentials in double (the ranking of close scores holds on every device).
    private static void LogSoftmax(Span<float> row)
    {
        float max = float.NegativeInfinity;
        foreach (float x in row)
        {
            if (x > max)
            {
                max = x;
            }
        }

        if (float.IsNegativeInfinity(max))
        {
            return;                                                             // no finite logit: no candidate from this row
        }

        double sum = 0;
        foreach (float x in row)
        {
            if (!float.IsNegativeInfinity(x))
            {
                sum += PortableMath.Exp(x - max);
            }
        }

        float shift = (float)(max + PortableMath.Log(sum));
        for (int i = 0; i < row.Length; i++)
        {
            row[i] -= shift;
        }
    }

    // Tokens that would complete an n-gram the sequence (prompt and generated) already holds.
    private static void BanRepeatedNgrams(Span<float> row, IReadOnlyList<int> prompt, List<int> generated, int n)
    {
        int length = prompt.Count + generated.Count;
        if (length < n)
        {
            return;
        }

        int At(int i) => i < prompt.Count ? prompt[i] : generated[i - prompt.Count];
        for (int start = 0; start + n <= length; start++)
        {
            bool same = true;
            for (int j = 0; j < n - 1 && same; j++)
            {
                same = At(start + j) == At(length - (n - 1) + j);
            }

            if (same && (uint)At(start + n - 1) < (uint)row.Length)
            {
                row[At(start + n - 1)] = float.NegativeInfinity;
            }
        }
    }

    // The row's `count` best tokens (score + log-probability), added to the candidates: a small ordered list, one pass.
    private static void TopCandidates(ReadOnlySpan<float> row, int beam, double score, int count, List<(int Beam, int Token, double Score)> candidates)
    {
        Span<int> tokens = count <= 64 ? stackalloc int[count] : new int[count];
        Span<float> values = count <= 64 ? stackalloc float[count] : new float[count];
        int held = 0;
        for (int t = 0; t < row.Length; t++)
        {
            float v = row[t];
            if (float.IsNegativeInfinity(v) || float.IsNaN(v) || held == count && v <= values[held - 1])
            {
                continue;
            }

            // Insert in descending order (ties keep the earlier token first).
            int at = held < count ? held : held - 1;
            while (at > 0 && values[at - 1] < v)
            {
                values[at] = values[at - 1];
                tokens[at] = tokens[at - 1];
                at--;
            }

            values[at] = v;
            tokens[at] = t;
            if (held < count)
            {
                held++;
            }
        }

        for (int i = 0; i < held; i++)
        {
            candidates.Add((beam, tokens[i], score + values[i]));
        }
    }

    // A finished hypothesis, ranked by its length-normalized score; at most `beams` are kept (the worst dropped).
    private static void AddFinished(List<(List<int> Tokens, List<float> LogProbs, double Score, double LogProb)> finished, List<int> tokens, List<float> logProbs,
        double logProb, int length, float penalty, int beams)
    {
        double score = logProb / PortableMath.Pow(Math.Max(length, 1), penalty);
        if (finished.Count >= beams)
        {
            int worst = 0;
            for (int i = 1; i < finished.Count; i++)
            {
                if (finished[i].Score < finished[worst].Score)
                {
                    worst = i;
                }
            }

            if (score <= finished[worst].Score)
            {
                return;
            }

            finished.RemoveAt(worst);
        }

        finished.Add((tokens, logProbs, score, logProb));
    }

    // Without early stopping: done when no live beam (the best candidate's score, at the length it would have) can beat
    // the worst finished hypothesis (transformers' BeamHypotheses.is_done).
    private static bool Finished(List<(List<int> Tokens, List<float> LogProbs, double Score, double LogProb)> finished, double bestLogProb, int length, float penalty)
    {
        double highest = penalty > 0 ? bestLogProb / PortableMath.Pow(length, penalty) : bestLogProb;
        double worst = double.PositiveInfinity;
        foreach (var f in finished)
        {
            worst = Math.Min(worst, f.Score);
        }

        return worst >= highest;
    }
}
