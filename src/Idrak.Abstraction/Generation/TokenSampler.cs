// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;

namespace Idrak.Abstraction.Generation;

/// <summary>
/// Samples the next token for a batch of sequences on the device that holds the logits, so the chosen ids can feed
/// the next decoding step without a round trip to the host. Randomness is counter-based (seed, step, row), so
/// results are reproducible and identical on the CPU and the devices up to floating-point rounding. Per-token statistics are
/// written to a device buffer and read back in chunks with <see cref="Read"/>. Logits that are not finite follow one rule on
/// every device: NaN is never sampled, +∞ wins (shared evenly among the +∞ tokens), and a row with neither a finite logit
/// nor a +∞ one is reported by <see cref="Read"/>.
/// </summary>
public sealed class TokenSampler : ITokenSampler
{
    /// <summary>The sampler a generation uses by default: this class, set from <paramref name="request"/>'s options.</summary>
    public static ITokenSampler Create(SamplerRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        var options = request.Options;
        return new TokenSampler(request.Device, request.Rows, request.Vocabulary, request.MaxSteps, request.HistoryCapacity)
        {
            Temperature = options.Temperature,
            TopK = options.TopK,
            TopP = options.TopP,
            MinP = options.MinP,
            RepeatPenalty = options.RepeatPenalty,
            RepeatLastN = options.RepeatLastN,
            PresencePenalty = options.PresencePenalty,
            FrequencyPenalty = options.FrequencyPenalty,
            Seed = (uint)(options.Seed ?? Random.Shared.Next()),
        };
    }

    /// <summary>True unless <see cref="RejectNonFinite"/>: sampling, penalties and statistics run on the device.</summary>
    public bool Recordable => !RejectNonFinite;

    /// <summary>
    /// Refuse logits that are not finite with an error before sampling, as version 1 of the default sampler did (the
    /// sampler of Idrak 0.3 failed on them; <c>TokenSamplers.Default(TokenSamplers.DefaultName, version: 1)</c> makes one).
    /// Reads the logits on the host every step, so a step is not recorded as a graph. Off by default: NaN logits are never
    /// sampled and +∞ ones win.
    /// </summary>
    public bool RejectNonFinite { get; set; }

    private const int StatsPerToken = 13;
    private readonly Tensor _stats;
    private readonly Tensor _step;
    private readonly Tensor _history;
    private readonly Tensor _historyLength;
    private readonly Tensor _work;

    /// <summary>Creates a sampler for <paramref name="rows"/> sequences over <paramref name="vocabulary"/> tokens, for up to <paramref name="maxSteps"/> steps.</summary>
    /// <param name="device">Where sampling runs (the logits' device).</param>
    /// <param name="rows">Sequences sampled per step.</param>
    /// <param name="vocabulary">Vocabulary size.</param>
    /// <param name="maxSteps">Capacity of the per-token statistics buffer.</param>
    /// <param name="historyCapacity">Tokens remembered per row for repetition penalties (the largest usable <see cref="RepeatLastN"/>).</param>
    public TokenSampler(Device device, int rows, int vocabulary, int maxSteps, int historyCapacity = 256)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(historyCapacity);
        Rows = rows;
        Vocabulary = vocabulary;
        MaxSteps = maxSteps;
        HistoryCapacity = historyCapacity;
        Ids = Tensor.ZeroIndices(rows, device, track: false);            // int32 words, as every device's sampler writes them
        _stats = Tensor.Persistent(new float[maxSteps * rows * StatsPerToken], [maxSteps, rows, StatsPerToken], device, requiresGrad: false);
        _step = Tensor.Persistent([0f], [1], device, requiresGrad: false);
        // [rows, historyCapacity] token ids as int32 words, as Ids: what every device's penalty and history kernels read and
        // write (a float32 ring's ids would read there as their bits); the CPU reads them as its indices.
        _history = Tensor.ZeroIndices(rows * historyCapacity, device, track: false);
        _historyLength = Tensor.Persistent([0f], [1], device, requiresGrad: false);
        _work = Tensor.Persistent(new float[rows * vocabulary], [rows, vocabulary], device, requiresGrad: false);
    }

    /// <summary>Tokens remembered per row for repetition penalties.</summary>
    public int HistoryCapacity { get; }

    /// <summary>Nucleus sampling: keep the smallest set of most likely tokens holding this share of the probability (1 = off).</summary>
    public float TopP { get; set; } = 1f;

    /// <summary>Keep only tokens at least this fraction as likely as the most likely one (0 = off).</summary>
    public float MinP { get; set; }

    /// <summary>Divides positive (multiplies negative) scores of tokens seen in the last <see cref="RepeatLastN"/> tokens (1 = off).</summary>
    public float RepeatPenalty { get; set; } = 1f;

    /// <summary>How many recent tokens the penalties look at (at most <see cref="HistoryCapacity"/>; 0 disables penalties).</summary>
    public int RepeatLastN { get; set; } = 64;

    /// <summary>Subtracted from the score of every token present in the recent window (0 = off).</summary>
    public float PresencePenalty { get; set; }

    /// <summary>Subtracted from a token's score once per occurrence in the recent window (0 = off).</summary>
    public float FrequencyPenalty { get; set; }

    /// <summary>
    /// Sets the recent-token history of every row (e.g. the prompt), which the repetition penalties look at, and which each
    /// sampled token then extends. Call before sampling (and not while recording a graph).
    /// </summary>
    public void SetHistory(IReadOnlyList<int> tokens)
    {
        var values = new int[Rows * HistoryCapacity];
        for (int t = Math.Max(0, tokens.Count - HistoryCapacity); t < tokens.Count; t++)
        {
            for (int r = 0; r < Rows; r++)
            {
                values[r * HistoryCapacity + t % HistoryCapacity] = tokens[t];
            }
        }

        _history.LoadIndices(values);
        _historyLength.FillInPlace(tokens.Count);
    }

    /// <summary>Sequences sampled per step.</summary>
    public int Rows { get; }

    /// <summary>Vocabulary size.</summary>
    public int Vocabulary { get; }

    /// <summary>Capacity of the statistics buffer.</summary>
    public int MaxSteps { get; }

    /// <summary>The most recently sampled ids, [rows] (device, int32: the words every device's sampler writes); reshape to [rows, 1] to feed the next step.</summary>
    public Tensor Ids { get; }

    /// <summary>Softmax temperature (fixed when a step using this sampler is recorded as a graph).</summary>
    public float Temperature { get; set; } = 1f;

    /// <summary>Restrict sampling to the k most likely tokens (0 = all).</summary>
    public int TopK { get; set; }

    /// <summary>Random seed.</summary>
    public uint Seed { get; set; }

    /// <summary>
    /// Samples one token per row from the last position of <paramref name="logits"/> ([rows, vocabulary] or
    /// [rows, steps, vocabulary]), stores ids and statistics, and advances the device-side step counter.
    /// </summary>
    public void Sample(Tensor logits)
    {
        int vocabulary = logits.Shape[^1];
        int steps = logits.Rank == 3 ? logits.Shape[1] : 1;
        if (vocabulary != Vocabulary || logits.Shape[0] != Rows)
        {
            throw new ArgumentException($"Expected [{Rows}, ..., {Vocabulary}] logits, got {Tensor.FormatShape(logits.Shape)}: the sampler was made for "
                + $"{Rows} row{(Rows == 1 ? "" : "s")} of {Vocabulary} logits (SamplerRequest.Vocabulary, the model's logit width), the model gave {logits.Shape[0]} of {vocabulary}.");
        }

        if (RejectNonFinite)
        {
            // The logits are read into a pooled buffer each step (they are rows × steps × vocabulary), returned in finally.
            int size = logits.Size;
            float[] values = ArrayPool<float>.Shared.Rent(size);
            try
            {
                logits.CopyTo(values.AsSpan(0, size));
                int bad = -1;
                for (int i = 0; i < size; i++)
                {
                    if (!float.IsFinite(values[i]))
                    {
                        bad = i;
                        break;
                    }
                }

                if (bad >= 0)
                {
                    throw new ArgumentException($"Logit {bad % vocabulary} of row {bad / (steps * vocabulary)} is {values[bad]}: this sampler (version 1) "
                        + "refuses logits that are not finite. The default sampler (version 2) never samples NaN and lets +∞ win.", nameof(logits));
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(values);
            }
        }

        var backend = logits.Backend;
        var source = logits.Storage;
        int rowStride = steps * vocabulary, rowOffset = (steps - 1) * vocabulary;
        int lastN = Math.Min(RepeatLastN, HistoryCapacity);
        if (lastN > 0 && (RepeatPenalty != 1f || PresencePenalty != 0f || FrequencyPenalty != 0f))
        {
            backend.PenalizeRows(source, _work.Storage, _history.Storage, _historyLength.Storage, Rows, Vocabulary,
                rowStride, rowOffset, HistoryCapacity, lastN, RepeatPenalty, PresencePenalty, FrequencyPenalty);
            source = _work.Storage;
            rowStride = vocabulary;
            rowOffset = 0;
        }

        backend.SampleRows(source, Ids.Storage, _stats.Storage, _step.Storage, Rows, Vocabulary,
            rowStride, rowOffset, Temperature, TopK, TopP, MinP, Seed);
        backend.HistoryPush(Ids.Storage, _history.Storage, _historyLength.Storage, Rows, HistoryCapacity);
        _historyLength.AddInPlace(1f);
        _step.AddInPlace(1f);
    }

    /// <summary>Restarts step counting (and the random stream) from step 0 and clears the penalty history.</summary>
    public void Reset()
    {
        _step.FillInPlace(0f);
        _historyLength.FillInPlace(0f);
    }

    /// <summary>
    /// Downloads the statistics of steps [<paramref name="fromStep"/>, <paramref name="toStep"/>) as [step][row] tokens (one
    /// synchronization).
    /// </summary>
    /// <exception cref="InvalidOperationException">A row had no logit to sample (all NaN or -∞; see <c>Backend.SampleRowsKernel</c>).</exception>
    public SampledToken[][] Read(int fromStep, int toStep)
    {
        int count = toStep - fromStep;
        int length = count * Rows * StatsPerToken;
        float[] raw = ArrayPool<float>.Shared.Rent(Math.Max(length, 1));      // returned in finally; tokens copy their values out
        try
        {
            _stats.CopyTo(raw.AsSpan(0, length), fromStep * Rows * StatsPerToken);
            return Tokens(raw, count, fromStep);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(raw);
        }
    }

    // The [step][row] tokens of the downloaded statistics.
    private SampledToken[][] Tokens(float[] raw, int count, int fromStep)
    {
        var result = new SampledToken[count][];
        for (int s = 0; s < count; s++)
        {
            result[s] = new SampledToken[Rows];
            for (int r = 0; r < Rows; r++)
            {
                int o = (s * Rows + r) * StatsPerToken;
                var alternatives = new (int, float)[5];
                for (int a = 0; a < 5; a++)
                {
                    alternatives[a] = ((int)raw[o + 3 + 2 * a], raw[o + 4 + 2 * a]);
                }

                if (raw[o] < 0)
                {
                    throw new InvalidOperationException($"Nothing to sample at step {fromStep + s}, row {r}: every logit was NaN or -∞, so the "
                        + "model's output is not finite (an overflow in its weights or activations, or a bad input). NaN logits are never "
                        + "sampled and +∞ ones win; a row needs at least one of either.");
                }

                result[s][r] = new SampledToken((int)raw[o], raw[o + 1], raw[o + 2], alternatives);
            }
        }

        return result;
    }

    /// <summary>
    /// The distribution <see cref="Sample"/> draws a row from, on the host: softmax(<paramref name="logits"/> / temperature)
    /// restricted by <paramref name="topK"/>, <paramref name="minP"/> and <paramref name="topP"/>, with the non-finite
    /// scores' rule (<c>Backend.SampleRowsKernel</c>), the same operations as the CPU sampler in the same order. Writes it
    /// to <paramref name="probabilities"/> (as long as the logits; it sums to 1) and returns true, or returns false when
    /// the row has nothing to sample (every logit NaN or -∞). Apply the penalties first (<see cref="Penalize"/>) to read
    /// what a step with penalties samples from. For a check on the host of what the sampler would choose (speculative decoding).
    /// </summary>
    /// <exception cref="ArgumentException"><paramref name="probabilities"/> is shorter than <paramref name="logits"/>.</exception>
    public static bool Probabilities(ReadOnlySpan<float> logits, Span<float> probabilities, float temperature, int topK, float topP, float minP)
    {
        if (probabilities.Length < logits.Length)
        {
            throw new ArgumentException($"{probabilities.Length} probabilities for {logits.Length} logits.", nameof(probabilities));
        }

        var weights = probabilities[..logits.Length];
        float[] top = ArrayPool<float>.Shared.Rent(Math.Max(1, Math.Min(topK, logits.Length)));
        float[]? candidateScores = null, candidateWeights = null;
        try
        {
            float sum = SamplingWeights.Compute(logits, weights, temperature, topK, topP, minP, top, ref candidateScores, ref candidateWeights);
            if (!(sum > 0f))
            {
                weights.Clear();
                return false;
            }

            for (int j = 0; j < weights.Length; j++)
            {
                weights[j] /= sum;                                           // as the sampler's statistics divide
            }

            return true;
        }
        finally
        {
            ArrayPool<float>.Shared.Return(top);
            if (candidateScores is not null)
            {
                ArrayPool<float>.Shared.Return(candidateScores);
                ArrayPool<float>.Shared.Return(candidateWeights!);
            }
        }
    }

    /// <summary>
    /// The repetition penalties a step applies (<c>Backend.PenalizeRowsKernel</c>), on the host: each distinct id of
    /// <paramref name="recent"/> (the last <see cref="RepeatLastN"/> tokens, oldest first) once, its score divided by
    /// <paramref name="repeat"/> when positive (multiplied when not), then lowered by <paramref name="presence"/> and by
    /// <paramref name="frequency"/> per occurrence; ids outside <paramref name="logits"/> skipped. The same operations as
    /// the CPU kernel, so <see cref="Probabilities"/> after it reads what a step with penalties samples from.
    /// </summary>
    public static void Penalize(Span<float> logits, ReadOnlySpan<int> recent, float repeat, float presence, float frequency)
    {
        for (int k = recent.Length - 1; k >= 0; k--)
        {
            int id = recent[k];
            if ((uint)id >= (uint)logits.Length || recent[(k + 1)..].Contains(id))
            {
                continue;                                                    // outside the logits, or penalized at its latest place
            }

            int count = 0;
            foreach (int other in recent)
            {
                count += other == id ? 1 : 0;
            }

            float x = logits[id];
            x = x > 0f ? x / repeat : x * repeat;
            logits[id] = x - presence - frequency * count;
        }
    }

    /// <inheritdoc />
    public void Dispose()
    {
        Ids.Dispose();
        _stats.Dispose();
        _step.Dispose();
        _history.Dispose();
        _historyLength.Dispose();
        _work.Dispose();
    }
}
