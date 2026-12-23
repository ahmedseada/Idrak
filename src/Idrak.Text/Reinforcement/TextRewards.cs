// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections.Concurrent;
using System.Globalization;
using System.Text.RegularExpressions;
using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Reinforcement;
using Idrak.Models;
using Idrak.Models.Abstractions;
using Idrak.Text.Abstractions;

namespace Idrak.Text.Reinforcement;

/// <summary>
/// The text rewards of Idrak.Text (Plan 27, R3, contract R-C4), each scoring an answer alone, their options their
/// constructors':
/// <list type="bullet">
/// <item><see cref="Metric"/> ("metric"): a tuning metric against the reference: its score for a metric where higher is
/// better, 1 less it for an error rate.</item>
/// <item><see cref="Pattern"/> ("regex"): 1 when the answer matches a pattern (whole: the whole answer; ignoring case or
/// not), else 0: a final-answer tag, a format.</item>
/// <item><see cref="Json"/> ("json"): 1 when the answer holds JSON as written, a repaired score (0.5 by default) when it
/// parses only after a repair (<see cref="JsonRepairs"/>' lenient one unless given), 0 when none.</item>
/// <item><see cref="Length"/> ("length"): a penalty past a budget: −penalty per unit beyond the budget (tokens, read from
/// the episode's info <see cref="EpisodeInfoKeys.Tokens"/>; words; characters).</item>
/// <item><see cref="Judge"/> ("judge"): a judge model's probability of its "yes" word against its "no" word
/// (<see cref="AnswerScorer"/>, any model the library loads; the question and the two words are the caller's, in the
/// judge's language).</item>
/// <item><see cref="Sum"/> ("sum"): a weighted sum, terms = "exact:1,length:0.1" (each a reward's name, or a metric's
/// through "metric"), each term's options as "term.key".</item>
/// </list>
/// </summary>
public static class TextRewards
{
    /// <summary>A tuning metric against the reference.</summary>
    public const string Metric = "metric";

    /// <summary>A regular expression the answer matches.</summary>
    public const string Pattern = "regex";

    /// <summary>The answer holds JSON.</summary>
    public const string Json = "json";

    /// <summary>A penalty past a length budget.</summary>
    public const string Length = "length";

    /// <summary>A judge model's yes.</summary>
    public const string Judge = "judge";

    /// <summary>A weighted sum of rewards.</summary>
    public const string Sum = "sum";

    /// <summary>
    /// Scores <paramref name="inputs"/> with a reward expression: one reward or metric name ("exact"), or terms with
    /// weights ("exact:1,length:0.1"), each term's options as "term.key" in <paramref name="options"/>. A term's name is
    /// first looked for among <paramref name="rewards"/> (the caller's: a plug-in's, an app's; walked in order, each asked by
    /// its name, case ignored), then among the library's.
    /// </summary>
    /// <param name="expression">The reward expression.</param>
    /// <param name="inputs">The answers to score.</param>
    /// <param name="options">The terms' options, written term.key.</param>
    /// <param name="rewards">The rewards handed over (a plug-in's, an app's), found by name before the library's.</param>
    /// <param name="families">The model families a judge term reads its model with (Idrak.Text.Plugins' BuiltInFamilies.All, an app's); none: a judge cannot load one.</param>
    /// <param name="kinds">The device kinds a judge term's device is found in (Idrak.Gpu's BuiltInDevices.All); null: the CPU's kind alone.</param>
    /// <param name="cancellationToken">Stops the call.</param>
    /// <exception cref="NotSupportedException">A term names no reward or tuning metric: the message names them, and those handed over.</exception>
    public static ValueTask<float[]> ScoreAsync(string expression, IReadOnlyList<RewardInput> inputs, IReadOnlyDictionary<string, string>? options = null,
        IReadOnlyList<IRewardFunction>? rewards = null, IFamilyProvider? families = null, IDeviceKinds? kinds = null, CancellationToken cancellationToken = default) =>
        RewardExpression.Parse(expression, options, rewards: rewards, families: families, kinds: kinds).ScoreAsync(inputs, cancellationToken);

    // The options by key the contract still passes: a reward's options are its constructor's, so every key is one it does
    // not take.
    internal static void NoOptions(string reward, IReadOnlyDictionary<string, string>? options)
    {
        if (options is { Count: > 0 })
        {
            throw new ArgumentException($"The reward {reward} takes its options as constructor parameters, not by key (given '{string.Join("', '", options.Keys)}').", nameof(options));
        }
    }
}

// "metric": a tuning metric against the reference: its score for a metric where higher is better, 1 less it for an
// error rate.
internal sealed class MetricReward(ITuningMetric metric, string metricName = TuningMetrics.ExactMatch) : IRewardFunction
{
    private readonly ITuningMetric _metric = metric ?? throw new ArgumentNullException(nameof(metric));

    public string Name => TextRewards.Metric;

    public ValueTask<float[]> ScoreAsync(IReadOnlyList<RewardInput> inputs, IReadOnlyDictionary<string, string>? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(inputs);
        TextRewards.NoOptions(Name, options);
        cancellationToken.ThrowIfCancellationRequested();
        var scores = new float[inputs.Count];
        for (int i = 0; i < inputs.Count; i++)
        {
            var input = inputs[i];
            string reference = input.Reference ?? throw new ArgumentException($"The reward {Name} ({metricName}) scores against a reference: input {i} has none.", nameof(inputs));
            double value = _metric.Score(input.Answer, reference).Value;
            scores[i] = (float)(_metric.LowerIsBetter ? 1 - value : value);
        }

        return ValueTask.FromResult(scores);
    }
}

// "regex": 1 when the answer matches the pattern (whole: the whole answer; ignoreCase), else 0.
internal sealed class RegexReward : IRewardFunction
{
    private readonly RegexMatchers _matchers;

    public RegexReward(string pattern, bool whole = false, bool ignoreCase = false)
    {
        ArgumentException.ThrowIfNullOrEmpty(pattern);
        _matchers = RegexMatchers.Of(whole ? $"^(?:{pattern})$" : pattern, RegexOptions.CultureInvariant | (ignoreCase ? RegexOptions.IgnoreCase : RegexOptions.None));
    }

    public string Name => TextRewards.Pattern;

    public ValueTask<float[]> ScoreAsync(IReadOnlyList<RewardInput> inputs, IReadOnlyDictionary<string, string>? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(inputs);
        TextRewards.NoOptions(Name, options);
        cancellationToken.ThrowIfCancellationRequested();
        var scores = new float[inputs.Count];
        var regex = _matchers.Take();
        try
        {
            for (int i = 0; i < inputs.Count; i++)
            {
                try
                {
                    scores[i] = regex.IsMatch(inputs[i].Answer) ? 1f : 0f;
                }
                catch (RegexMatchTimeoutException)
                {
                    scores[i] = 0f;                                     // a pattern that does not finish matching does not match
                }
            }
        }
        finally
        {
            _matchers.Give(regex);
        }

        return ValueTask.FromResult(scores);
    }
}

// The matchers of one pattern and its flags, for the process: Regex instances lent one to a scoring call at a time, so
// calls on several threads match with their own (one Regex shared by threads makes a new matcher for each match another
// thread starts), and a reward made again for the same pattern (an expression parsed per call) takes the same ones.
internal sealed class RegexMatchers
{
    // The patterns' matchers, each made once: a few, walked in order; a new one added (the array copied) under the lock.
    private static RegexMatchers[] s_all = [];
    private static readonly Lock s_gate = new();

    private readonly string _pattern;
    private readonly RegexOptions _flags;
    private readonly Regex?[] _free = new Regex?[Math.Clamp(Environment.ProcessorCount, 1, 64)];   // a free matcher per slot, or null

    private RegexMatchers(string pattern, RegexOptions flags) => (_pattern, _flags) = (pattern, flags);

    /// <summary>The matchers of <paramref name="pattern"/> with <paramref name="flags"/>.</summary>
    public static RegexMatchers Of(string pattern, RegexOptions flags)
    {
        if (Find(Volatile.Read(ref s_all), pattern, flags) is { } known)
        {
            return known;
        }

        lock (s_gate)
        {
            if (Find(s_all, pattern, flags) is { } made)
            {
                return made;
            }

            var matchers = new RegexMatchers(pattern, flags);
            Volatile.Write(ref s_all, [.. s_all, matchers]);
            return matchers;
        }
    }

    /// <summary>A free matcher (taken from its slot), else a new one; give it back with <see cref="Give"/>.</summary>
    public Regex Take()
    {
        for (int i = 0; i < _free.Length; i++)
        {
            if (Interlocked.Exchange(ref _free[i], null) is { } regex)
            {
                return regex;
            }
        }

        return new Regex(_pattern, _flags, TimeSpan.FromSeconds(1));
    }

    /// <summary>A matcher given back into a free slot (dropped when every slot holds one).</summary>
    public void Give(Regex regex)
    {
        for (int i = 0; i < _free.Length; i++)
        {
            if (Interlocked.CompareExchange(ref _free[i], regex, null) is null)
            {
                return;
            }
        }
    }

    private static RegexMatchers? Find(RegexMatchers[] all, string pattern, RegexOptions flags)
    {
        foreach (var matchers in all)
        {
            if (matchers._flags == flags && string.Equals(matchers._pattern, pattern, StringComparison.Ordinal))
            {
                return matchers;
            }
        }

        return null;
    }
}

// "json": 1 when the answer holds JSON as written, `repaired` (0.5) when only the repair (the lenient one unless given)
// parses it, else 0.
internal sealed class JsonReward(float repaired = 0.5f, IJsonRepair? repair = null) : IRewardFunction
{
    public string Name => TextRewards.Json;

    public ValueTask<float[]> ScoreAsync(IReadOnlyList<RewardInput> inputs, IReadOnlyDictionary<string, string>? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(inputs);
        TextRewards.NoOptions(Name, options);
        cancellationToken.ThrowIfCancellationRequested();
        var scores = new float[inputs.Count];
        for (int i = 0; i < inputs.Count; i++)
        {
            var result = repair is null ? JsonRepairs.Parse(inputs[i].Answer) : repair.Repair(inputs[i].Answer);
            scores[i] = result is null ? 0f : result.Repaired ? repaired : 1f;
        }

        return ValueTask.FromResult(scores);
    }
}

// "length": −penalty per unit past budget (unit: tokens from the episode's info, words or characters; budget 256,
// penalty 1 / budget unless given).
internal sealed class LengthReward : IRewardFunction
{
    private readonly float _budget, _penalty;
    private readonly string _unit;

    public LengthReward(float budget = 256f, string unit = "tokens", float? penalty = null)
    {
        if (!(budget >= 0f))
        {
            throw new ArgumentException($"The reward {TextRewards.Length}'s budget is 0 or more.", nameof(budget));
        }

        _budget = budget;
        _unit = unit is "tokens" or "words" or "characters" ? unit : throw new ArgumentException($"The reward {TextRewards.Length}'s unit is tokens, words or characters, not '{unit}'.", nameof(unit));
        _penalty = penalty ?? 1f / Math.Max(1f, budget);
    }

    public string Name => TextRewards.Length;

    public ValueTask<float[]> ScoreAsync(IReadOnlyList<RewardInput> inputs, IReadOnlyDictionary<string, string>? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(inputs);
        TextRewards.NoOptions(Name, options);
        float budget = _budget;
        float penalty = _penalty;
        string unit = _unit;
        cancellationToken.ThrowIfCancellationRequested();
        var scores = new float[inputs.Count];
        for (int i = 0; i < inputs.Count; i++)
        {
            var input = inputs[i];
            double count = unit switch
            {
                "tokens" => input.Info is { } info && info.TryGet(EpisodeInfoKeys.Tokens, out int n) ? n
                    : throw new ArgumentException($"The reward {Name} in tokens reads the episode's info \"tokens\" (an environment made with a tokenizer gives it); "
                                                  + $"input {i} has none: give unit=words or unit=characters.", nameof(inputs)),
                "words" => input.Answer.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries).Length,
                _ => input.Answer.Length,
            };
            scores[i] = (float)(-penalty * Math.Max(0, count - budget));
        }

        return ValueTask.FromResult(scores);
    }
}

// A reward handed over, scored with its term's options as they are (the reward checks them).
internal sealed class OptionedReward(IRewardFunction reward, IReadOnlyDictionary<string, string> termOptions) : IRewardFunction
{
    public string Name => reward.Name;

    public ValueTask<float[]> ScoreAsync(IReadOnlyList<RewardInput> inputs, IReadOnlyDictionary<string, string>? options = null, CancellationToken cancellationToken = default)
    {
        TextRewards.NoOptions(Name, options);
        return reward.ScoreAsync(inputs, termOptions, cancellationToken);
    }
}

// "sum": a weighted sum, terms = "exact:1,length:0.1" (rewards, or metrics through metric; those handed over first), each
// term's options as term.key in termOptions.
internal sealed class SumReward(string terms, IReadOnlyDictionary<string, string>? termOptions = null, IReadOnlyList<IRewardFunction>? rewards = null,
    IFamilyProvider? families = null, IDeviceKinds? kinds = null) : IRewardFunction
{
    public string Name => TextRewards.Sum;

    public ValueTask<float[]> ScoreAsync(IReadOnlyList<RewardInput> inputs, IReadOnlyDictionary<string, string>? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(inputs);
        TextRewards.NoOptions(Name, options);
        ArgumentException.ThrowIfNullOrWhiteSpace(terms);
        return RewardExpression.Parse(terms, termOptions, skip: "terms", rewards, families, kinds).ScoreAsync(inputs, cancellationToken);
    }
}

/// <summary>
/// The judge reward ("judge", <see cref="TextRewards.Judge"/>): a judge model's probability of its "yes" word over its
/// "no" word after a question about the answer (<see cref="AnswerScorer.Choose"/>, nothing generated). Made with a
/// scorer it uses that judge (an app's own model, already loaded); made with a model's folder it loads that model on its
/// device on first use and keeps it for the process (<see cref="Release"/> frees it). The question and the two words are
/// the caller's, in the judge's language; none is assumed.
/// </summary>
public sealed class JudgeReward : IRewardFunction
{
    private readonly AnswerScorer? _scorer;
    private readonly string? _model;
    private readonly string _device = "cpu";
    private readonly int _maxLength = 2048;
    private readonly string _question, _yes, _no;
    private readonly IDeviceKinds? _kinds;
    private readonly IFamilyProvider? _families;
    private (PretrainedModel Model, AnswerScorer Scorer)? _loaded;
    private readonly Lock _gate = new();

    /// <summary>A judge on the model in <paramref name="model"/>, loaded on <paramref name="device"/> on first use.</summary>
    /// <param name="model">The judge's folder.</param>
    /// <param name="question">What the judge is asked, in its language.</param>
    /// <param name="yes">The judge's word for yes.</param>
    /// <param name="no">The judge's word for no.</param>
    /// <param name="device">The device the judge is loaded on ("cuda:0"), found in <paramref name="kinds"/>.</param>
    /// <param name="maxLength">The longest prompt the judge reads, in tokens.</param>
    /// <param name="kinds">
    /// The device kinds <paramref name="device"/> is found in, walked in order, each kind's own name compared (Idrak.Gpu's
    /// <c>BuiltInDevices.All</c>); null: the CPU's kind alone.
    /// </param>
    /// <param name="families">The model families the judge's model is read with (Idrak.Text.Plugins' BuiltInFamilies.All, an app's); null: none, and the load says so.</param>
    public JudgeReward(string model, string question, string yes, string no, string device = "cpu", int maxLength = 2048, IDeviceKinds? kinds = null, IFamilyProvider? families = null)
        : this(question, yes, no, TextRewards.Judge)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(model);
        ArgumentException.ThrowIfNullOrWhiteSpace(device);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxLength);
        _model = model;
        _device = device;
        _maxLength = maxLength;
        _kinds = kinds;
        _families = families;
    }

    /// <summary>A judge on <paramref name="scorer"/>'s model, named <paramref name="name"/>.</summary>
    /// <param name="scorer">The judge's scorer, its model already loaded.</param>
    /// <param name="question">What the judge is asked, in its language.</param>
    /// <param name="yes">The judge's word for yes.</param>
    /// <param name="no">The judge's word for no.</param>
    /// <param name="name">What messages call the reward.</param>
    public JudgeReward(AnswerScorer scorer, string question, string yes, string no, string name = TextRewards.Judge)
        : this(question, yes, no, name)
    {
        ArgumentNullException.ThrowIfNull(scorer);
        _scorer = scorer;
    }

    private JudgeReward(string question, string yes, string no, string name)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(question);
        ArgumentException.ThrowIfNullOrWhiteSpace(yes);
        ArgumentException.ThrowIfNullOrWhiteSpace(no);
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        (_question, _yes, _no, Name) = (question, yes, no, name);
    }

    /// <summary>What messages call the reward.</summary>
    public string Name { get; }

    /// <inheritdoc />
    public ValueTask<float[]> ScoreAsync(IReadOnlyList<RewardInput> inputs, IReadOnlyDictionary<string, string>? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(inputs);
        TextRewards.NoOptions(Name, options);
        string question = _question, yes = _yes, no = _no;
        cancellationToken.ThrowIfCancellationRequested();
        if (inputs.Count == 0)
        {
            return ValueTask.FromResult(Array.Empty<float>());
        }

        var scorer = _scorer ?? Load();
        var prompts = inputs.Select(i => (IReadOnlyList<ChatMessage>)
            [new ChatMessage("system", question), new ChatMessage("user", i.Reference is null ? $"{i.Prompt}\n\n{i.Answer}" : $"{i.Prompt}\n\n{i.Answer}\n\n{i.Reference}")]).ToList();
        AnswerChoice[] choices;
        lock (_gate)
        {
            choices = scorer.Choose(prompts, [yes, no]);
        }

        return ValueTask.FromResult(choices.Select(c => float.IsFinite((float)c.Probabilities[0]) ? (float)c.Probabilities[0] : 0f).ToArray());
    }

    private AnswerScorer Load()
    {
        lock (_gate)
        {
            if (_loaded is null)
            {
                var judge = PretrainedModel.Load(_model!, new PretrainedOptions { Device = DeviceOf(_device, _kinds), ChatTemplateReader = JinjaChatTemplate.Reader, Families = _families });
                judge.Network.Eval();
                _loaded = (judge, new AnswerScorer(judge, _maxLength));
            }

            return _loaded.Value.Scorer;
        }
    }

    // The device `text` names, found by walking `kinds` (the CPU's kind alone when none were given), each kind's own name
    // compared, ignoring case.
    private static Device DeviceOf(string text, IDeviceKinds? kinds)
    {
        IReadOnlyList<IDeviceKind> walked = kinds?.Kinds ?? [CpuDevices.Kind];
        var (name, ordinal) = DeviceName.Split(text);
        foreach (var kind in walked)
        {
            if (kind.Name.Equals(name, StringComparison.OrdinalIgnoreCase) && (uint)ordinal < (uint)kind.Devices.Count)
            {
                return kind.Devices[ordinal];
            }
        }

        throw new InvalidOperationException(DeviceName.Unknown(text, walked));
    }

    /// <summary>Disposes the judge model this reward loaded.</summary>
    public void Release()
    {
        lock (_gate)
        {
            _loaded?.Model.Dispose();
            _loaded = null;
        }
    }
}

// A reward expression: one reward or metric name, or weighted terms "exact:1,length:0.1"; each term's options come as
// "term.key" (a term that is a metric is scored by the metric reward with metric=name). Scores add in the terms' order.
internal sealed class RewardExpression
{
    private readonly List<(IRewardFunction Reward, float Weight)> _terms = [];

    // A term's reward of a name, made with the term's own options (a switch over the library's rewards, case ignored):
    // metric (metric: a tuning metric's name, exact unless given; the rest its options), regex (pattern; whole, ignore_case),
    // json (repaired: a number, 0.5; repair: lenient), length (budget, 256; unit: tokens, words or characters; penalty),
    // judge (model, question, yes, no; device, cpu; max_length, 2048), sum (terms; the rest its terms' options); any
    // other name a tuning metric's, scored by the metric reward. Before them, the rewards handed over (the caller's, walked in
    // order, each asked by its name), which take the term's options as they are. None: "not registered", naming all.
    private static IRewardFunction RewardNamed(string name, IReadOnlyDictionary<string, string> options, IReadOnlyList<IRewardFunction>? rewards, IFamilyProvider? families,
        IDeviceKinds? kinds)
    {
        string key = name.Trim();
        bool Is(string reward) => key.Equals(reward, StringComparison.OrdinalIgnoreCase);
        foreach (var handed in rewards ?? [])
        {
            if (Is(handed.Name))
            {
                return options.Count == 0 ? handed : new OptionedReward(handed, options);
            }
        }

        if (Is(TextRewards.Metric))
        {
            string metric = Text(options, "metric") ?? TuningMetrics.ExactMatch;
            return new MetricReward(TuningMetrics.Of(metric, options, skip: "metric"), metric);
        }

        if (Is(TextRewards.Pattern))
        {
            Only(key, options, "pattern", "whole", "ignore_case");
            return new RegexReward(Text(options, "pattern") ?? throw new ArgumentException($"The reward {key} needs its pattern (regex.pattern)."),
                Flag(key, options, "whole"), Flag(key, options, "ignore_case"));
        }

        if (Is(TextRewards.Json))
        {
            Only(key, options, "repaired", "repair");
            if (Text(options, "repair") is { } repair && !repair.Equals(JsonRepairs.Lenient, StringComparison.OrdinalIgnoreCase))
            {
                throw new NotSupportedException($"The JSON repair '{repair}' is not registered (the library's: {JsonRepairs.Lenient}).");
            }

            return new JsonReward(Number(key, options, "repaired", 0.5f));
        }

        if (Is(TextRewards.Length))
        {
            Only(key, options, "budget", "unit", "penalty");
            string unit = Text(options, "unit") ?? "tokens";
            if (unit is not ("tokens" or "words" or "characters"))
            {
                throw new ArgumentException($"The reward {key}'s unit takes tokens, words or characters, not '{unit}'.");
            }

            return new LengthReward(Number(key, options, "budget", 256f), unit, options.ContainsKey("penalty") ? Number(key, options, "penalty", 0f) : null);
        }

        if (Is(TextRewards.Judge))
        {
            Only(key, options, "model", "question", "yes", "no", "device", "max_length");
            string Needed(string option) => Text(options, option) ?? throw new ArgumentException($"The reward {key} needs its {option} ({key}.{option}).");
            return new JudgeReward(Needed("model"), Needed("question"), Needed("yes"), Needed("no"), Text(options, "device") ?? "cpu",
                (int)Number(key, options, "max_length", 2048f), kinds, families);
        }

        if (Is(TextRewards.Sum))
        {
            return new SumReward(Text(options, "terms") ?? throw new ArgumentException($"The reward {key} needs its terms (sum.terms)."), options, rewards, families, kinds);
        }

        if (TuningMetrics.Names.Any(n => n.Equals(key, StringComparison.OrdinalIgnoreCase)))
        {
            return new MetricReward(TuningMetrics.Of(key, options), key);
        }

        throw new NotSupportedException($"The reward or metric '{name}' is not registered (handed over: {(rewards is { Count: > 0 } ? string.Join(", ", rewards.Select(r => r.Name)) : "none")}; "
            + $"the rewards: {TextRewards.Metric}, {TextRewards.Pattern}, {TextRewards.Json}, {TextRewards.Length}, {TextRewards.Judge}, {TextRewards.Sum}; "
            + $"the tuning metrics: {string.Join(", ", TuningMetrics.Names)}).");
    }

    // A term's text option, or null where it is not given.
    private static string? Text(IReadOnlyDictionary<string, string> options, string key) => options.TryGetValue(key, out string? value) ? value : null;

    // A term's number option (invariant), or `otherwise` where it is not given.
    private static float Number(string reward, IReadOnlyDictionary<string, string> options, string key, float otherwise) =>
        !options.TryGetValue(key, out string? text) ? otherwise
            : float.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out float value) && float.IsFinite(value) ? value
            : throw new ArgumentException($"The reward {reward}'s {key} takes a number, not '{text}'.");

    // A term's flag option: true or false (case ignored), false where it is not given.
    private static bool Flag(string reward, IReadOnlyDictionary<string, string> options, string key) =>
        options.TryGetValue(key, out string? text)
            ? bool.TryParse(text, out bool value) ? value : throw new ArgumentException($"The reward {reward}'s {key} takes true or false, not '{text}'.")
            : false;

    // Refuses an option the reward does not take, naming the ones it does.
    private static void Only(string reward, IReadOnlyDictionary<string, string> options, params string[] taken)
    {
        foreach (var option in options)
        {
            if (Array.IndexOf(taken, option.Key) < 0)
            {
                throw new ArgumentException($"The reward {reward} takes no option '{option.Key}' (it takes {string.Join(", ", taken)}).");
            }
        }
    }



    // `skip`: a key of the caller's own among the options (a sum's "terms"), passed over. `rewards`: the caller's, found by
    // name before the library's. `families` and `kinds`: what a judge term reads its model with and finds its device in.
    public static RewardExpression Parse(string expression, IReadOnlyDictionary<string, string>? options, string? skip = null, IReadOnlyList<IRewardFunction>? rewards = null,
        IFamilyProvider? families = null, IDeviceKinds? kinds = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(expression);
        var result = new RewardExpression();
        var names = new List<string>();
        foreach (var part in expression.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            int colon = part.LastIndexOf(':');
            string name = (colon < 0 ? part : part[..colon]).Trim();
            float weight = colon < 0 ? 1f
                : float.TryParse(part[(colon + 1)..], NumberStyles.Float, CultureInfo.InvariantCulture, out float w) && float.IsFinite(w) ? w
                : throw new ArgumentException($"The reward term '{part}' has no number for its weight (\"exact:1,length:0.1\").");
            if (name.Equals(TextRewards.Sum, StringComparison.OrdinalIgnoreCase))
            {
                throw new ArgumentException("A reward expression's terms are rewards or metrics, not sum itself.");
            }

            // The term's own options (term.key, the term's name in any case), a later key over an earlier one.
            var own = new List<KeyValuePair<string, string>>(4);
            foreach (var (key, value) in options ?? OrderedNames<string>.Empty)
            {
                if (key.Length > name.Length && key[name.Length] == '.' && key.StartsWith(name, StringComparison.OrdinalIgnoreCase))
                {
                    own.Add(new(key[(name.Length + 1)..], value));
                }
            }

            var reward = RewardNamed(name, own.Count == 0 ? OrderedNames<string>.Empty : new OrderedNames<string>(own), rewards, families, kinds);
            names.Add(name);
            result._terms.Add((reward, weight));
        }

        if (result._terms.Count == 0)
        {
            throw new ArgumentException($"The reward expression '{expression}' names no reward.");
        }

        foreach (var key in options?.Keys ?? [])
        {
            if (key == skip)
            {
                continue;
            }

            int dot = key.IndexOf('.');
            if (dot <= 0 || !names.Contains(key[..dot], StringComparer.OrdinalIgnoreCase))
            {
                throw new ArgumentException($"The reward option '{key}' names no term of '{expression}' (a term's options are written term.key).");
            }
        }

        return result;
    }

    public async ValueTask<float[]> ScoreAsync(IReadOnlyList<RewardInput> inputs, CancellationToken cancellationToken)
    {
        var totals = new double[inputs.Count];
        foreach (var (reward, weight) in _terms)
        {
            var scores = await reward.ScoreAsync(inputs, cancellationToken: cancellationToken).ConfigureAwait(false);
            for (int i = 0; i < totals.Length; i++)
            {
                totals[i] += (double)weight * scores[i];
            }
        }

        return [.. totals.Select(t => (float)t)];
    }
}
