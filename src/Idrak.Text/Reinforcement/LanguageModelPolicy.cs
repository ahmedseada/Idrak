// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Abstraction.Cluster;
using Idrak.Abstraction.Reinforcement;
using Idrak.Text.Abstractions;
using Idrak.Text.Generation;

namespace Idrak.Text.Reinforcement;

/// <summary>
/// Settings of a <see cref="LanguageModelPolicy"/>. The ones a run may need to change without code read an environment
/// variable when it is set (the value given in code wins): <see cref="EpisodeTurns.EnvironmentVariable"/>,
/// <see cref="BehaviorVariable"/>, <see cref="TeacherWeightVariable"/>, <see cref="DivergenceVariable"/>,
/// <see cref="SpreadPassesVariable"/>, <see cref="CacheFormatVariable"/>.
/// </summary>
public sealed record LanguageModelPolicyOptions
{
    /// <summary>Behaviour log-probabilities recomputed by the training forward once per rollout batch (the first ratio exactly 1).</summary>
    public const string Recompute = "recompute";

    /// <summary>Behaviour log-probabilities as the sampler drew them (after its temperature and filters).</summary>
    public const string Sampler = "sampler";

    /// <summary>The variable of <see cref="Behavior"/>: recompute or sampler.</summary>
    public const string BehaviorVariable = "IDRAK_RL_BEHAVIOR";

    /// <summary>The variable of <see cref="TeacherWeight"/>.</summary>
    public const string TeacherWeightVariable = "IDRAK_RL_TEACHER_WEIGHT";

    /// <summary>The variable of <see cref="Divergence"/> (a <see cref="TeacherDivergences"/> name).</summary>
    public const string DivergenceVariable = "IDRAK_RL_DIVERGENCE";

    /// <summary>The variable of <see cref="SpreadPasses"/>: on or off.</summary>
    public const string SpreadPassesVariable = "IDRAK_RL_SPREAD_PASSES";

    /// <summary>The variable of <see cref="CacheFormat"/>: a key/value cache format's name.</summary>
    public const string CacheFormatVariable = "IDRAK_RL_KV";

    /// <summary>The most tokens a reply samples.</summary>
    public int MaxNewTokens { get; init; } = 256;

    /// <summary>
    /// Whether an observation's tools are described in the system message (<see cref="Generation.ChatGenerator.ToolsInPrompt"/>):
    /// null (the default) when the model's template renders no tools; true always; false never (a small model's context).
    /// </summary>
    public bool? ToolsInPrompt { get; init; }

    /// <summary>
    /// The context window replies are generated in; null: the model's. A reply ends where the window does, and the episode
    /// whose reply filled it ends there, truncated (<see cref="ActionRecord.EndsEpisode"/>).
    /// </summary>
    public int? ContextLength { get; init; }

    /// <summary>
    /// Generation settings the policy starts from (stop sequences, chunk size, a loop's stop); its sampling (temperature,
    /// top-k, top-p, min-p, the penalties, the seed) comes from each call's <see cref="ActionSampling"/>, so the policy
    /// samples its distribution as it is. Null: the defaults.
    /// </summary>
    public GenerationOptions? Generation { get; init; }

    /// <summary>
    /// The key/value cache format replies are generated with, by name (<see cref="KeyValueLayouts.Of"/>: float32, float16,
    /// auto), <see cref="CacheFormatVariable"/> when set; null: the library's float32 layout
    /// (<see cref="KeyValueLayouts.For"/>). The trained log-probabilities are the training forward's either way
    /// (<see cref="Behavior"/>).
    /// </summary>
    public string? CacheFormat { get; init; } = Setting(CacheFormatVariable);

    /// <summary>The reasoning mode of observations that give none (null: the template's default).</summary>
    public bool? Think { get; init; }

    /// <summary>How a multi-turn episode trains: <see cref="EpisodeTurns.Auto"/> (the default), episode or turn (<see cref="EpisodeTurns.EnvironmentVariable"/>).</summary>
    public string Turns { get; init; } = Setting(EpisodeTurns.EnvironmentVariable) ?? EpisodeTurns.Auto;

    /// <summary>Where the behaviour log-probabilities come from: <see cref="Recompute"/> (the default) or <see cref="Sampler"/> (<see cref="BehaviorVariable"/>).</summary>
    public string Behavior { get; init; } = Setting(BehaviorVariable) ?? Recompute;

    /// <summary>
    /// The weight of a teacher term added to the policy loss (on-policy distillation beside the reward,
    /// <see cref="FineTuningLosses.OnPolicyDistillation"/>; the teacher is the session's <see cref="FineTuningOptions.Teacher"/>);
    /// 0 (the default): none (<see cref="TeacherWeightVariable"/>).
    /// </summary>
    public float TeacherWeight { get; init; } = SettingFloat(TeacherWeightVariable) ?? 0f;

    /// <summary>The teacher term's divergence (<see cref="TeacherDivergences"/>; "reverse" by default, <see cref="DivergenceVariable"/>).</summary>
    public string Divergence { get; init; } = Setting(DivergenceVariable) ?? TeacherDivergences.Reverse;

    /// <summary>The generalized Jensen-Shannon weight of the teacher term, in (0, 1).</summary>
    public float Beta { get; init; } = 0.5f;

    /// <summary>The temperature both distributions of the teacher term are softened by.</summary>
    public float TeacherTemperature { get; init; } = 1f;

    /// <summary>
    /// On a cluster (the session opened with <see cref="FineTuningOptions.Cluster"/>): whether a rollout batch's behaviour
    /// and reference passes (<see cref="FineTuningSession.LogProbabilities"/>, no gradient) are spread over the ranks, each
    /// computing every world-th of the pass's batches (the batches one process makes, so each sequence's values are one
    /// process's whichever rank computes them) and the values gathered, rather than every rank computing all of them. On by default (<see cref="SpreadPassesVariable"/>: on or off); in one process it
    /// changes nothing.
    /// </summary>
    public bool SpreadPasses { get; init; } = SettingSwitch(SpreadPassesVariable) ?? true;

    /// <summary>
    /// The preference losses a run's <c>ReinforcementOptions.PreferenceLoss</c> may name besides the library's (an app's own,
    /// made with its options): walked in order, each asked by its name (case ignored), before the library's
    /// (<see cref="FineTuningLosses.Preference"/>: dpo, orpo, simpo); one handed over takes no loss options by key. None by default.
    /// </summary>
    public IReadOnlyList<IFineTuningLoss> PreferenceLosses { get; init; } = [];

    internal static string? Setting(string name) => Environment.GetEnvironmentVariable(name) is { Length: > 0 } value ? value.Trim() : null;

    internal static bool? SettingSwitch(string name) => Setting(name)?.ToLowerInvariant() switch
    {
        null => null,
        "on" or "true" or "1" or "yes" => true,
        "off" or "false" or "0" or "no" => false,
        var other => throw new ArgumentException($"{name}={other} is not on or off."),
    };

    internal static float? SettingFloat(string name) =>
        Setting(name) is not { } text ? null
        : float.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out float value) && float.IsFinite(value) ? value
        : throw new ArgumentException($"{name}={text} is not a number.");
}

/// <summary>
/// A language model as a reinforcement-learning policy (Plan 27, R3, contract R-C3): observations are conversations
/// (<see cref="ChatObservation"/>), actions the assistant's replies. It acts through <see cref="ChatGenerator.ChatBatch"/>
/// on the session's live adapters with the token ids recorded (<see cref="GenerationOptions.ReturnTokens"/>), and updates
/// through <see cref="FineTuningSession.Step"/> with the policy loss (<see cref="FineTuningLosses.Policy"/>) on exactly the
/// ids sampled: each episode laid out by <see cref="EpisodeTurns"/> (only the replies trained), each token's advantage its
/// turn's, the reference the base model (adapters off; computed only for a loss that reads it,
/// <see cref="IPolicyLoss.NeedsReference"/>), the behaviour log-probabilities recomputed once per rollout batch
/// by the training forward or taken from the sampler (<see cref="LanguageModelPolicyOptions.Behavior"/>), and a teacher
/// term beside the policy loss when asked (<see cref="LanguageModelPolicyOptions.TeacherWeight"/>). Idrak.Text does not
/// reference Idrak.Reinforcement: the policy meets its trainer and losses through Idrak.Abstraction's contracts.
/// <para>
/// <b>On a cluster</b> (Plan 27, R3b: a session opened with <see cref="FineTuningOptions.Cluster"/>, one policy per rank,
/// each on its rank's device with the same weights): the policy is an <see cref="IRolloutRanks{TObservation, TAction}"/>,
/// so a rollout collector gives each rank its share of a rollout's episodes to generate and step, and
/// <see cref="Gather"/> brings every rank's episodes to every rank in rank order; each rank then lays out the whole batch
/// alike, its behaviour and reference passes spread over the ranks (<see cref="LanguageModelPolicyOptions.SpreadPasses"/>),
/// and <see cref="Update"/> is the session's data-parallel step (each rank trains its share of the step's batches and the
/// gradients are summed).
/// </para>
/// Not thread-safe: one trainer drives it.
/// </summary>
public sealed class LanguageModelPolicy : IPreferencePolicy<ChatObservation, ChatMessage>, IRolloutRanks<ChatObservation, ChatMessage>
{
    private readonly bool _ownsSession;
    private readonly IFineTuningLoss? _teacher;
    private object? _batch;                                  // the rollout batch laid out
    private List<TrainingSequence>[] _sequences = [];        // its episodes' sequences, with their values and log-probabilities
    private EpisodeLayout[] _layouts = [];
    private bool _hasReference;                              // its sequences carry the reference's log-probabilities
    private object? _pairBatch;                              // the batch whose pairs are encoded (UpdatePreferences)
    private IReadOnlyList<PreferenceChoice>? _pairChoices;
    private string? _pairReference;                          // the reference its pairs carry, or null for none
    private readonly List<PreferencePair> _pairs = [];       // reused from round to round: the memory stays flat
    private double _pairMargin = double.NaN;                 // the mean log p(chosen) − log p(rejected) at the round's start
    private ChatTranscriptEncoder? _encoder;
    private (string Name, IReadOnlyDictionary<string, string>? Options, IFineTuningLoss Loss)? _preference;
    private bool _disposed;

    // The key/value layout the option or its variable names (KeyValueLayouts.Of: float32, float16, auto); with neither,
    // the built-in float32 layout.
    private static IKeyValueLayout CacheLayout(string? name) =>
        (name ?? System.Environment.GetEnvironmentVariable(LanguageModelPolicyOptions.CacheFormatVariable)) is { Length: > 0 } named
            ? KeyValueLayouts.Of(named)
            : KeyValueLayouts.For(KeyValueFormat.Float32);

    /// <summary>A policy over <paramref name="session"/>'s model and adapters.</summary>
    /// <param name="session">The fine-tuning session the policy samples from and trains.</param>
    /// <param name="options">Its settings; null for the defaults (and the variables').</param>
    /// <param name="ownsSession">Whether disposing the policy disposes the session (true by default).</param>
    /// <exception cref="ArgumentException">A setting out of its range (an unknown turn layout or behaviour, a weight that is not finite).</exception>
    /// <exception cref="InvalidOperationException">A teacher weight without a teacher, or a teacher of another vocabulary.</exception>
    /// <exception cref="NotSupportedException">The session's teacher is a file.</exception>
    public LanguageModelPolicy(FineTuningSession session, LanguageModelPolicyOptions? options = null, bool ownsSession = true)
    {
        ArgumentNullException.ThrowIfNull(session);
        options ??= new LanguageModelPolicyOptions();
        _ = EpisodeTurns.Parse(options.Turns);
        if (!options.Behavior.Equals(LanguageModelPolicyOptions.Recompute, StringComparison.OrdinalIgnoreCase)
            && !options.Behavior.Equals(LanguageModelPolicyOptions.Sampler, StringComparison.OrdinalIgnoreCase))
        {
            throw new ArgumentException($"The behaviour log-probabilities come from '{LanguageModelPolicyOptions.Recompute}' or '{LanguageModelPolicyOptions.Sampler}', "
                                        + $"not '{options.Behavior}' ({LanguageModelPolicyOptions.BehaviorVariable}).", nameof(options));
        }

        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(options.MaxNewTokens);
        if (!float.IsFinite(options.TeacherWeight) || options.TeacherWeight < 0f)
        {
            throw new ArgumentException($"The teacher weight is a finite number, 0 or more, not {options.TeacherWeight} ({LanguageModelPolicyOptions.TeacherWeightVariable}).", nameof(options));
        }

        if (options.TeacherWeight > 0f)
        {
            var teacher = session.Options.Teacher
                ?? throw new InvalidOperationException("A teacher weight needs a teacher: open the session with FineTuningOptions.Teacher (DistillationTeachers.FromModel).");
            DistillationTeachers.CheckOnPolicy(teacher, session.Model.Tokenizer ?? throw new InvalidOperationException("The student has no tokenizer."));
            _teacher = FineTuningLosses.OnPolicyDistillation(options.Divergence, options.TeacherTemperature, options.Beta);
        }

        Session = session;
        Options = options;
        _ownsSession = ownsSession;
        var chat = session.Generator(CacheLayout(options.CacheFormat),
            options.ContextLength);
        Chat = options.ToolsInPrompt is null ? chat : new Generation.ChatGenerator(chat.Generator, chat.Template) { ToolsInPrompt = options.ToolsInPrompt };
    }

    /// <summary>The session the policy samples from and trains.</summary>
    public FineTuningSession Session { get; }

    /// <summary>The policy's settings.</summary>
    public LanguageModelPolicyOptions Options { get; }

    /// <summary>The chat model the policy acts with (the session's, on its live adapters).</summary>
    public ChatGenerator Chat { get; }

    /// <summary>This rank of the session's cluster; 0 in one process.</summary>
    public int Rank => Session.Sync?.Rank ?? 0;

    /// <summary>The ranks of the session's cluster; 1 in one process.</summary>
    public int WorldSize => Session.Sync?.WorldSize ?? 1;

    /// <inheritdoc/>
    public IStopAgreement? StopAgreement => Session.Sync is { WorldSize: > 1 } ? Session.Stop : null;

    /// <summary>
    /// Every rank's episodes, in rank order, this rank's <paramref name="mine"/> among them (the objects given; the others'
    /// sent as bytes: text conversations, the ids and log-probabilities as sampled, rewards, ends and info). A collective of
    /// the session's cluster: every rank calls it once per rollout. In one process it returns <paramref name="mine"/>.
    /// </summary>
    /// <exception cref="NotSupportedException">A message holds a part that is not text (images are not sent between ranks).</exception>
    public IReadOnlyList<Trajectory<ChatObservation, ChatMessage>> Gather(IReadOnlyList<Trajectory<ChatObservation, ChatMessage>> mine, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(mine);
        cancellationToken.ThrowIfCancellationRequested();
        if (Session.Sync is not { WorldSize: > 1 } sync)
        {
            return [.. mine];
        }

        var gathered = RolloutExchange.Gather(sync.Collectives, RolloutExchange.Write(mine));
        var all = new List<Trajectory<ChatObservation, ChatMessage>>();
        for (int r = 0; r < gathered.Length; r++)
        {
            all.AddRange(r == sync.Rank ? mine : RolloutExchange.Read(gathered[r]));
        }

        return all;
    }

    /// <summary>
    /// A reply to each conversation, generated together (<see cref="ChatGenerator.ChatBatch"/>): sampled at the call's
    /// temperature from its seed with no top-k, top-p, min-p or penalty (greedy: the most likely token), so the
    /// policy's distribution is what samples. Each record holds the prompt ids, the reply ids and their log-probabilities
    /// as sampled. A reply ends where the context window does (<see cref="GenerationOptions.SlideContext"/> off), so its ids
    /// follow its prompt; a reply that filled the window ends its episode (<see cref="ActionRecord.EndsEpisode"/>: the
    /// rollout truncates it), as does a prompt the window no longer holds (its most recent part kept, a token's reply).
    /// Completes synchronously.
    /// </summary>
    /// <exception cref="InvalidOperationException">A reply's window slid all the same (a generator that ignores <see cref="GenerationOptions.SlideContext"/>).</exception>
    public ValueTask<PolicyActions<ChatMessage>> ActAsync(IReadOnlyList<ChatObservation> observations, ActionSampling sampling, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(observations);
        ArgumentNullException.ThrowIfNull(sampling);
        if (observations.Count == 0)
        {
            return ValueTask.FromResult(new PolicyActions<ChatMessage>([], []));
        }

        var generation = (Options.Generation ?? new GenerationOptions()) with
        {
            Temperature = sampling.Greedy ? 0f : sampling.Temperature, TopK = sampling.Greedy ? 1 : 0, TopP = 1f, MinP = 0f,
            RepeatPenalty = 1f, PresencePenalty = 0f, FrequencyPenalty = 0f, Seed = sampling.Seed,
            NumPredict = Options.MaxNewTokens, NumCtx = Options.ContextLength ?? Session.Model.MaxPositions,
            ReturnTokens = true, ReturnLogProbabilities = true, SlideContext = false,
        };
        int window = Math.Clamp(generation.NumCtx, 2, Chat.Generator.ContextLength);   // the window the generator uses
        var requests = observations.Select(o => new ChatRequest((o ?? throw new ArgumentException("An observation is null.", nameof(observations))).Messages,
            o.Tools is { Count: > 0 } ? o.Tools : null, o.Think ?? Options.Think, generation)).ToList();
        var replies = Chat.ChatBatch(requests, cancellationToken);
        var actions = new ChatMessage[replies.Count];
        var records = new ActionRecord[replies.Count];
        for (int i = 0; i < replies.Count; i++)
        {
            var reply = replies[i];
            var tokens = reply.Tokens ?? throw new InvalidOperationException("The generator gave no token ids (GenerationOptions.ReturnTokens).");
            if (reply.Stats is { ContextResets: > 0 })
            {
                throw new InvalidOperationException($"Reply {i} slid its context window ({window} tokens) although GenerationOptions.SlideContext is off: its ids no longer follow its prompt.");
            }

            actions[i] = reply.Message ?? new ChatMessage("assistant", "");
            records[i] = new ActionRecord(tokens.Reply, tokens.LogProbabilities ?? throw new InvalidOperationException("The generator gave no log-probabilities."),
                float.NaN, tokens.Prompt) { EndsEpisode = tokens.Prompt.Length + tokens.Reply.Length >= window };
        }

        return ValueTask.FromResult(new PolicyActions<ChatMessage>(actions, records));
    }

    /// <summary>
    /// The training layout of episodes of <paramref name="batch"/> (all when <paramref name="episodes"/> is null): what
    /// <see cref="Update"/> trains on, before the values and log-probabilities are added.
    /// </summary>
    public IReadOnlyList<EpisodeLayout> Lay(RolloutBatch<ChatObservation, ChatMessage> batch, IReadOnlyList<int>? episodes = null)
    {
        ArgumentNullException.ThrowIfNull(batch);
        return [.. (episodes ?? [.. Enumerable.Range(0, batch.Episodes)]).Select(e => EpisodeTurns.Lay(batch.Trajectories[e].Records, Options.Turns))];
    }

    /// <summary>
    /// One optimizer step on the episodes <paramref name="episodes"/> of <paramref name="batch"/> with <paramref name="loss"/>
    /// (and the teacher term when <see cref="LanguageModelPolicyOptions.TeacherWeight"/> is set). The first update on a
    /// batch lays its episodes out and computes, before any weight moves, the reference log-probabilities and (with
    /// <see cref="LanguageModelPolicyOptions.Recompute"/>) the behaviour ones: its own episodes in one pass, in the batches
    /// its step then makes of them, and the others in another, so its ratios are exactly 1 on any device; later
    /// mini-batches and epochs of the same batch reuse them.
    /// </summary>
    public UpdateStats Update(RolloutBatch<ChatObservation, ChatMessage> batch, IPolicyLoss loss, IReadOnlyList<int>? episodes = null,
        IReadOnlyDictionary<string, string>? lossOptions = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(batch);
        ArgumentNullException.ThrowIfNull(loss);
        IReadOnlyList<int> chosen = episodes ?? [.. Enumerable.Range(0, batch.Episodes)];
        if (chosen.Count == 0 || chosen.Any(e => (uint)e >= (uint)batch.Episodes))
        {
            throw new ArgumentException($"The mini-batch names episodes of the batch's {batch.Episodes} (at least one).", nameof(episodes));
        }

        Prepare(batch, loss.NeedsReference(lossOptions), chosen);

        var sequences = chosen.SelectMany(e => _sequences[e]).ToList();
        var objective = FineTuningLosses.Policy(loss, lossOptions);
        if (_teacher is not null)
        {
            objective = FineTuningLosses.Add(objective, _teacher, Options.TeacherWeight);
        }

        var step = Session.Step(sequences, objective);
        int units = chosen.Sum(e => batch.Trajectories[e].Units);
        var metrics = new Dictionary<string, double>(StringComparer.Ordinal)
        {
            ["learning_rate"] = step.LearningRate,
            ["tokens_per_second"] = step.TokensPerSecond,
            ["sequences"] = sequences.Count,
            ["episodes_as_one_sequence"] = chosen.Count(e => _layouts[e].Mode == EpisodeTurns.Episode) / (double)chosen.Count,
        };
        return new UpdateStats(step.Loss, chosen.Count, units, metrics);
    }

    // Lays out every episode of a batch once (the first update on it, on `first`): its sequences, each trained token's
    // advantage (its turn's), the reference's log-probabilities when the loss reads them, and the behaviour's (recomputed by
    // the training forward before any step on the batch, or as sampled). The reference (the adapters off) does not move
    // with the steps, so a later update whose loss reads it adds it then.
    private void Prepare(RolloutBatch<ChatObservation, ChatMessage> batch, bool needsReference, IReadOnlyList<int> first)
    {
        if (ReferenceEquals(batch, _batch))
        {
            if (needsReference && !_hasReference)
            {
                var laid = _sequences.SelectMany(s => s).ToList();
                var values = LogProbabilities(laid, adapters: false);
                for (int e = 0, k = 0; e < _sequences.Length; e++)
                {
                    for (int i = 0; i < _sequences[e].Count; i++, k++)
                    {
                        _sequences[e][i] = _sequences[e][i] with { ReferenceLogProbabilities = values[k] };
                    }
                }

                _hasReference = true;
            }

            return;
        }

        var layouts = new EpisodeLayout[batch.Episodes];
        for (int e = 0; e < batch.Episodes; e++)
        {
            layouts[e] = EpisodeTurns.Lay(batch.Trajectories[e].Records, Options.Turns);
        }

        bool recompute = Options.Behavior.Equals(LanguageModelPolicyOptions.Recompute, StringComparison.OrdinalIgnoreCase);
        var behavior = recompute ? FirstUpdateShaped(layouts, first, adapters: true) : null;
        var reference = needsReference ? FirstUpdateShaped(layouts, first, adapters: false) : null;
        var advantages = batch.Advantages;
        var offsets = batch.Offsets;
        var sequences = new List<TrainingSequence>[batch.Episodes];
        for (int e = 0, k = 0; e < batch.Episodes; e++)
        {
            var trajectory = batch.Trajectories[e];
            // The episode's units in turn order: each one's advantage (its step's) and sampled log-probability.
            var values = new float[trajectory.Units];
            var sampled = new float[trajectory.Units];
            for (int s = 0, at = 0; s < trajectory.Steps; s++)
            {
                var record = trajectory.Records[s];
                values.AsSpan(at, record.Units).Fill(advantages[offsets[e] + s]);
                record.LogProbabilities.CopyTo(sampled, at);
                at += record.Units;
            }

            sequences[e] = new List<TrainingSequence>(layouts[e].Sequences.Count);
            int unit = 0;
            foreach (var sequence in layouts[e].Sequences)
            {
                int count = sequence.TrainedTokens;
                var own = values[unit..(unit + count)];
                double sum = 0;
                foreach (float v in own)
                {
                    sum += v;
                }

                sequences[e].Add(sequence with
                {
                    Value = (float)(sum / Math.Max(1, count)),
                    TokenValues = own,
                    BehaviorLogProbabilities = behavior is null ? sampled[unit..(unit + count)] : behavior[k],
                    ReferenceLogProbabilities = reference?[k],
                });
                unit += count;
                k++;
            }

            if (unit != trajectory.Units)
            {
                throw new InvalidOperationException($"Episode {trajectory.Index}'s sequences train {unit} tokens for its {trajectory.Units} sampled.");
            }
        }

        (_batch, _layouts, _sequences, _hasReference) = (batch, layouts, sequences, needsReference);
    }

    // log p of the trained tokens of `all` with the adapters on or off (FineTuningSession.LogProbabilities). On a cluster
    // with SpreadPasses the pass's batches (made alike on every rank, the ones one process makes) are shared out, every
    // world-th to each rank, and every rank's values gathered in the order it computed them: each sequence gets the values
    // its batch gives in one process, whichever rank ran it (another way of cutting the sequences would pack other batches,
    // whose shapes may pick other kernels and so other last bits than the update's forward).
    // The log-probabilities of every episode's sequences (in episode order, as Prepare reads them), computed in the shapes
    // the first update's step makes: the first update's episodes in one pass (MakeBatches of exactly its sequences, as its
    // step makes them: a device whose kernels follow a batch's rows sums them as that step does, so its ratios are exactly
    // 1), the other episodes in another. One pass where the first update takes every episode.
    private float[][] FirstUpdateShaped(EpisodeLayout[] layouts, IReadOnlyList<int> first, bool adapters)
    {
        var taken = new bool[layouts.Length];
        foreach (int e in first)
        {
            taken[e] = true;
        }

        int[] rest = [.. Enumerable.Range(0, layouts.Length).Where(e => !taken[e])];
        var perEpisode = new float[layouts.Length][][];
        foreach (var group in (IReadOnlyList<int>[])[first, rest])
        {
            if (group.Count == 0)
            {
                continue;
            }

            var values = LogProbabilities([.. group.SelectMany(e => layouts[e].Sequences)], adapters);
            int at = 0;
            foreach (int e in group)
            {
                perEpisode[e] = values[at..(at + layouts[e].Sequences.Count)];
                at += layouts[e].Sequences.Count;
            }
        }

        return [.. perEpisode.SelectMany(v => v)];
    }

    private float[][] LogProbabilities(List<TrainingSequence> all, bool adapters)
    {
        if (Session.Sync is not { WorldSize: > 1 } sync || !Options.SpreadPasses)
        {
            return Session.LogProbabilities(all, adapters);
        }

        var (mine, shares) = Session.SharedLogProbabilities(all, adapters, sync.Rank, sync.WorldSize);
        var own = shares[sync.Rank];
        var packed = new float[own.Sum(i => mine[i]!.Length)];
        for (int j = 0, at = 0; j < own.Length; j++)
        {
            mine[own[j]]!.CopyTo(packed, at);
            at += mine[own[j]]!.Length;
        }

        var gathered = RolloutExchange.Gather(sync.Collectives, packed);
        var result = new float[all.Count][];
        for (int r = 0; r < shares.Length; r++)
        {
            int at = 0;
            foreach (int i in shares[r])
            {
                int count = all[i].TrainedTokens;
                result[i] = gathered[r][at..(at + count)];
                at += count;
            }
        }

        for (int i = 0; i < result.Length; i++)
        {
            result[i] ??= [];                                              // too short to be in a batch: nothing trained
        }

        return result;
    }

    /// <inheritdoc/>
    public void CheckPreferences(string loss, IReadOnlyDictionary<string, string>? lossOptions = null, string reference = PreferenceReferences.Previous)
    {
        _ = PreferenceReferences.Parse(reference);
        _ = PreferenceLoss(loss, lossOptions);
    }

    /// <summary>
    /// One optimizer step on the preference <paramref name="pairs"/> of <paramref name="batch"/> (<see cref="PreferencePairs"/>
    /// turns them into token sequences, only the answers trained) with the preference loss <paramref name="loss"/> of
    /// <see cref="PreferenceLosses"/> (<see cref="FineTuningSession.StepPairs"/>). The first update on a batch's pairs
    /// computes, for a loss that reads a reference, its log-probabilities once before any weight moves: with the adapters
    /// as they are then (<see cref="PreferenceReferences.Previous"/>: iterative preference training, each round against
    /// the last round's adapter) or off (<see cref="PreferenceReferences.Base"/>); later epochs on the same pairs reuse
    /// them. Metrics: "pairs", "reward-margin" (the choices' mean margin, when they have one) and, against the previous
    /// adapter, "margin" (the mean log p(chosen) − log p(rejected) at the round's start, from the reference's own pass).
    /// The teacher term (<see cref="LanguageModelPolicyOptions.TeacherWeight"/>) is not added to a preference step.
    /// </summary>
    public UpdateStats UpdatePreferences(RolloutBatch<ChatObservation, ChatMessage> batch, IReadOnlyList<PreferenceChoice> pairs, string loss,
        IReadOnlyDictionary<string, string>? lossOptions = null, string reference = PreferenceReferences.Previous)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(batch);
        ArgumentNullException.ThrowIfNull(pairs);
        var objective = PreferenceLoss(loss, lossOptions);
        reference = PreferenceReferences.Parse(reference);
        PreparePairs(batch, pairs, objective.NeedsReference ? reference : null);
        double rewardSum = 0;
        int rewarded = 0;
        foreach (var choice in pairs)
        {
            if (float.IsFinite(choice.Margin))
            {
                rewardSum += choice.Margin;
                rewarded++;
            }
        }

        var metrics = new Dictionary<string, double>(StringComparer.Ordinal) { ["pairs"] = _pairs.Count };
        if (rewarded > 0)
        {
            metrics["reward-margin"] = rewardSum / rewarded;
        }

        if (double.IsFinite(_pairMargin))
        {
            metrics["margin"] = _pairMargin;
        }

        if (_pairs.Count == 0)
        {
            return new UpdateStats(0f, 0, 0, metrics);
        }

        var step = Session.StepPairs(_pairs, objective);
        int units = 0;
        foreach (var pair in _pairs)
        {
            units += pair.Chosen.TrainedTokens + pair.Rejected.TrainedTokens;
        }

        metrics["learning_rate"] = step.LearningRate;
        metrics["tokens_per_second"] = step.TokensPerSecond;
        int episodes = 0;
        for (int e = 0; e < batch.Episodes; e++)
        {
            foreach (var choice in pairs)
            {
                if (choice.Chosen.Episode == e || choice.Rejected.Episode == e)
                {
                    episodes++;
                    break;
                }
            }
        }

        return new UpdateStats(step.Loss, episodes, units, metrics);
    }

    // The preference loss by name, made once while the name and the options are the same (a run asks with the same each round).
    private IFineTuningLoss PreferenceLoss(string name, IReadOnlyDictionary<string, string>? options)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        if (_preference is { } made && string.Equals(made.Name, name, StringComparison.OrdinalIgnoreCase) && ReferenceEquals(made.Options, options))
        {
            return made.Loss;
        }

        IFineTuningLoss? loss = null;
        foreach (var handed in Options.PreferenceLosses)
        {
            if (string.Equals(handed.Name, name.Trim(), StringComparison.OrdinalIgnoreCase))
            {
                loss = options is { Count: > 0 }
                    ? throw new ArgumentException($"The preference loss {handed.Name} was handed over made with its options; it takes none by key (given '{string.Join("', '", options.Keys)}').", nameof(options))
                    : handed;
                break;
            }
        }

        try
        {
            loss ??= FineTuningLosses.Preference(name, options);
        }
        catch (NotSupportedException e) when (Options.PreferenceLosses.Count > 0)
        {
            throw new NotSupportedException($"{e.Message} Handed over: {string.Join(", ", Options.PreferenceLosses.Select(l => l.Name))}.", e);
        }

        _preference = (name, options, loss);
        return loss;
    }

    // Encodes a batch's pairs once (the first update on them) and, when the loss reads a reference, its log-probabilities
    // with the adapters as they are now (previous) or off (base), before any step on them.
    private void PreparePairs(RolloutBatch<ChatObservation, ChatMessage> batch, IReadOnlyList<PreferenceChoice> choices, string? reference)
    {
        if (ReferenceEquals(batch, _pairBatch) && ReferenceEquals(choices, _pairChoices) && (reference is null || reference == _pairReference))
        {
            return;
        }

        bool same = ReferenceEquals(batch, _pairBatch) && ReferenceEquals(choices, _pairChoices);
        if (!same)
        {
            _pairs.Clear();
            _pairMargin = double.NaN;
            _pairReference = null;
            bool kept = false;
            foreach (var choice in choices)
            {
                kept |= !choice.Chosen.IsSampled || !choice.Rejected.IsSampled;
            }

            if (kept && _encoder is null)
            {
                var tokenizer = Session.Model.Tokenizer ?? throw new InvalidOperationException("The model has no tokenizer: a kept text cannot be encoded.");
                _encoder = new ChatTranscriptEncoder(Session.Model.JinjaTemplate ?? throw new InvalidOperationException("The model has no Jinja chat template: a kept text cannot be encoded."),
                    tokenizer);
            }

            PreferencePairs.Encode(batch.Trajectories, choices, _encoder, _pairs);
            (_pairBatch, _pairChoices) = (batch, choices);
        }

        if (reference is null || _pairs.Count == 0)
        {
            return;
        }

        var flat = FineTuner.Flatten(_pairs);
        bool previous = reference == PreferenceReferences.Previous;
        var values = Session.LogProbabilities(flat, adapters: previous);
        double margin = 0;
        for (int p = 0; p < _pairs.Count; p++)
        {
            float[] chosen = values[2 * p], rejected = values[2 * p + 1];
            _pairs[p] = new PreferencePair(_pairs[p].Chosen with { ReferenceLogProbabilities = chosen }, _pairs[p].Rejected with { ReferenceLogProbabilities = rejected });
            margin += Sum(chosen) - Sum(rejected);
        }

        _pairMargin = previous ? margin / _pairs.Count : double.NaN;
        _pairReference = reference;
    }

    // In index order, in double precision.
    private static double Sum(float[] values)
    {
        double sum = 0;
        foreach (float v in values)
        {
            sum += v;
        }

        return sum;
    }

    /// <summary>Writes the adapters, the optimizer's state and the steps done (<see cref="FineTuningSession.Checkpoint"/>).</summary>
    public void Save(string path)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        Session.Checkpoint(path);
    }

    /// <summary>Loads what <see cref="Save"/> wrote (<see cref="FineTuningSession.Restore"/>).</summary>
    public void Load(string path)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        Session.Restore(path);
        _batch = null;
        _pairBatch = null;
    }

    /// <summary>Releases the session when the policy owns it.</summary>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        (_batch, _sequences, _layouts) = (null, [], []);
        (_pairBatch, _pairChoices) = (null, null);
        _pairs.Clear();
        if (_ownsSession)
        {
            Session.Dispose();
        }
    }
}
