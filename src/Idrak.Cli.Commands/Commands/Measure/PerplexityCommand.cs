// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using System.Globalization;
using System.Text.Json.Nodes;
using Idrak.Cli.Shared;
using Idrak.Models;

namespace Idrak.Cli.Commands.Measure;

/// <summary>
/// <c>idrak score MODEL FILE</c> (also <c>idrak perplexity</c>): the perplexity of a text's tokens, exp of their mean
/// negative log-likelihood, read in windows of the model's context, to compare fine-tunes on the same text.
/// </summary>
internal sealed class PerplexityCommand : Command
{
    public override string Name => "score";

    public override IReadOnlyCollection<string> Aliases => ["perplexity"];

    public override string Summary => "Score a text under a model: its perplexity (compare fine-tunes)";

    public override string Usage =>
        "MODEL FILE [options]\n\n" +
        "The text is tokenized and read in windows of --window tokens (each window starts afresh, a prompt pass through\n" +
        "the key/value cache generation takes); every token after the first of a window is scored (from the\n" +
        "--score-from'th). Lower is better; compare runs on the same text, window, scored tokens and cache.\n\n" +
        "Options:\n" +
        "  -k, --kv FORMAT       the key/value cache the windows are read through: float32, float16, int8, int8row, bfloat16\n" +
        "                        or auto (default IDRAK_KV_CACHE_TYPE, else auto: the precision gate's choice, as\n" +
        "                        generation's)\n" +
        "      --context N       the model's context length; --adapter DIR: merge an adapter first\n" +
        ModelChoices.WeightsHelp + "\n" +
        "      --window N        tokens per window (default the context, at most 1024)\n" +
        "      --max-tokens N    score only the first N tokens of the text\n" +
        "      --score-from N    score each window's tokens from its Nth on, the first N predicted from those before\n" +
        "                        (default 1: every token after the first; 257 with --window 512: the tokens\n" +
        "                        llama.cpp's perplexity tool scores, its windows' second halves)\n\n" +
        "Examples:\n" +
        "  idrak score org/model wiki.txt\n" +
        "  idrak score org/model wiki.txt -j";

    public override IReadOnlyCollection<string> ValueOptions => [.. ModelChoices.ValueOptions, ModelChoices.WeightsOption, "--window", "--max-tokens", "--score-from"];

    public override IReadOnlyDictionary<string, string> ShortForms { get; } = ShortFormTable.From(ModelChoices.ShortForms.Append(KeyValuePair.Create("-w", ModelChoices.WeightsOption)));

    public override int Run(CommandContext context)
    {
        string modelName = context.Argument(0, "MODEL");
        string file = context.Argument(1, "FILE (the text to score)");
        if (context.Positional.Count > 2)
        {
            throw new UsageException("score takes a model and one text file.");
        }

        if (!File.Exists(file))
        {
            throw new UsageException($"No file {file}: give a text file to score.");
        }

        var choice = ModelChoices.Choose(context, modelName);
        // A window's cache is all a score holds (each window starts afresh): the placement keeps room for that many positions
        // (the window asked, else the default's most), not a generation's context.
        using var model = ModelChoices.Load(context, choice, placementContext: Math.Max(2, context.IntOption("--window", DefaultWindow)));
        var tokenizer = model.Tokenizer ?? throw new InvalidOperationException($"{choice.Model} has no tokenizer (tokenizer.json).");
        int window = context.IntOption("--window", Math.Min(model.MaxPositions, DefaultWindow));
        if (window < 2 || window > model.MaxPositions)
        {
            throw new UsageException($"--window needs 2 to {model.MaxPositions} tokens (the model's context), not {window}.");
        }

        int from = context.IntOption("--score-from", 1);
        if (from < 1 || from >= window)
        {
            throw new UsageException($"--score-from needs 1 to {window - 1} (a window's tokens), not {from}.");
        }

        var ids = tokenizer.Encode(File.ReadAllText(file));
        int maxTokens = context.IntOption("--max-tokens", int.MaxValue);
        if (maxTokens < 2)
        {
            throw new UsageException("--max-tokens needs at least 2 tokens.");
        }

        if (ids.Count > maxTokens)
        {
            ids = [.. ids.Take(maxTokens)];
        }

        if (ids.Count < 2)
        {
            throw new InvalidOperationException($"{file} has {ids.Count} token(s); perplexity needs at least 2.");
        }

        // The cache generation takes for this model and choice (--kv, IDRAK_KV_CACHE_TYPE, else the gate's), so the score
        // carries what the cache's format costs.
        var cache = ModelChoices.CreateGenerator(model, choice).ChosenCacheLayout;
        string kv = KeyValueLayouts.NameOf(cache);
        // Each window's line carries the device's memory and the process's private bytes, so a run shows whether what a
        // window takes is given back before the next.
        var result = Measure(model, ids, window, context.Device, (done, total) => context.Detail(string.Create(CultureInfo.InvariantCulture,
            $"  {done} of {total} tokens · {ComputeResources.GetMemoryUsage(context.Device)} · private bytes {PrivateBytes() / 1048576.0:F0} MiB")), from, cache);
        context.Write(string.Create(CultureInfo.InvariantCulture, $"{choice.Model} on {context.Device}, KV cache {kv}: perplexity {result.Perplexity:F3}"));
        context.Write(string.Create(CultureInfo.InvariantCulture, $"{result.Scored} tokens scored in {result.Windows} window(s) of up to {window} · mean negative log-likelihood {result.MeanNll:F4} · {result.Seconds:F1} s"));
        context.WriteJson(new JsonObject
        {
            ["model"] = choice.Model,
            ["device"] = context.Device.ToString(),
            ["file"] = file,
            ["perplexity"] = result.Perplexity,
            ["mean_nll"] = result.MeanNll,
            ["tokens"] = ids.Count,
            ["scored_tokens"] = result.Scored,
            ["window"] = window,
            ["score_from"] = from,
            ["kv"] = kv,
            ["windows"] = result.Windows,
            ["seconds"] = result.Seconds,
        });
        return ExitCodes.Ok;
    }

    // The process's private bytes (on a device whose memory is the system's, its storages count here too).
    private static long PrivateBytes()
    {
        using var process = Process.GetCurrentProcess();
        return process.PrivateMemorySize64;
    }

    /// <summary>The outcome of <see cref="Measure"/>.</summary>
    internal sealed record Result(double Perplexity, double MeanNll, int Scored, int Windows, double Seconds);

    // The tokens a window holds when --window is not given: the model's context, at most this.
    private const int DefaultWindow = 1024;

    /// <summary>
    /// Scores <paramref name="ids"/> in windows: every position predicts the next token from the window so far, the
    /// tokens from each window's <paramref name="from"/>th on scored (1: every token after the first); each window a
    /// prompt pass through a key/value cache of <paramref name="cache"/>'s layout, or, without one, the whole window at
    /// once without a cache.
    /// </summary>
    internal static Result Measure(PretrainedModel model, IReadOnlyList<int> ids, int window, Device device, Action<int, int>? progress = null, int from = 1,
        IKeyValueLayout? cache = null)
    {
        var watch = Stopwatch.StartNew();
        var network = model.Network;
        var head = network[network.Count - 1];
        double sum = 0;
        int scored = 0, windows = 0;
        int scoredRows = Losses.TokenLogProbabilityRows;                  // the rows a window scores at a time: fewer once a shortage asked (kept for the next)
        using var noGrad = Autograd.NoGrad();
        for (int start = 0; start + 1 < ids.Count; start += window)
        {
            int length = Math.Min(window, ids.Count - start);
            if (length <= from)
            {
                break;
            }

            // A window that meets a shortage of the device's memory runs again with room made (TextGenerator.WithRoom: the
            // experts' caches, then fewer rows scored at a time, then layers to the host); its tensors in a scope of its own.
            int at = start;
            int[] targets = [.. ids.Skip(start + from).Take(length - from)];
            var logProbabilities = Idrak.Generation.TextGenerator.WithRoom(network, device, length, "idrak score", rowsAtOnce =>
            {
                scoredRows = rowsAtOnce;
                using var scope = new TensorScope();
                var input = Tensor.From([.. ids.Skip(at).Take(length).Select(i => (float)i)], [1, length], device);
                using var decoding = cache is null ? null : new DecodingContext(device, 1, length, cache);
                var hidden = decoding is null ? network.ForwardFirst(input, network.Count - 1) : network.ForwardCached(input, decoding, network.Count - 1);
                var flat = hidden.Reshape(length, hidden.Shape[^1]);
                int[] rows = [.. Enumerable.Range(from - 1, length - from)];
                return Losses.TokenLogProbabilities(flat, head.Forward, rows, targets, rowsAtOnce);
            }, scoredRows, Idrak.Generation.TextGenerator.LeastPiece(null));
            sum -= logProbabilities.Sum(v => (double)v);
            scored += logProbabilities.Length;
            windows++;
            progress?.Invoke(start + length, ids.Count);
        }

        double mean = sum / Math.Max(1, scored);
        return new Result(Math.Exp(mean), mean, scored, windows, watch.Elapsed.TotalSeconds);
    }
}
