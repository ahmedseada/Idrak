// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Reinforcement;

namespace Idrak.Reinforcement.Plugins.Coding;

/// <summary>
/// What the <c>coding</c> environment reports in its steps' info (<see cref="EnvironmentStep{TObservation}.Info"/>), and
/// the coding rewards read: every step gives <see cref="Rounds"/>, <see cref="ToolCalls"/> and <see cref="ToolErrors"/>;
/// the last one also the task, the verification and the files the agent changed where the hidden tests go.
/// </summary>
public static class CodingInfo
{
    /// <summary>The task's id: "task".</summary>
    public static EpisodeInfoKey<string> Task { get; } = new("task");

    /// <summary>The assistant's replies so far: "rounds" (<see cref="EpisodeInfoKeys.Rounds"/>).</summary>
    public static EpisodeInfoKey<int> Rounds => EpisodeInfoKeys.Rounds;

    /// <summary>The tool calls made so far: "tool_calls".</summary>
    public static EpisodeInfoKey<int> ToolCalls { get; } = new("tool_calls");

    /// <summary>The tool calls that failed or returned an error so far: "tool_errors".</summary>
    public static EpisodeInfoKey<int> ToolErrors { get; } = new("tool_errors");

    /// <summary>Whether every verification command passed: "verify_passed".</summary>
    public static EpisodeInfoKey<bool> VerifyPassed { get; } = new("verify_passed");

    /// <summary>The task's verification commands: "verify_commands".</summary>
    public static EpisodeInfoKey<int> VerifyCommands { get; } = new("verify_commands");

    /// <summary>The verification commands that passed (in order, before the first that failed): "verify_passed_commands".</summary>
    public static EpisodeInfoKey<int> VerifyPassedCommands { get; } = new("verify_passed_commands");

    /// <summary>The files the agent changed where the hidden tests go, comma-separated ('/' paths); empty for none: "test_edits".</summary>
    public static EpisodeInfoKey<string> TestEdits { get; } = new("test_edits");

    /// <summary>"test-edits" when the episode was refused for them (the option refuse-test-edits): verification did not run and counts as failed: "refused".</summary>
    public static EpisodeInfoKey<string> Refused { get; } = new("refused");

    /// <summary>How the episode ended: a <see cref="CodingOutcome"/> name (Passed, Failed, OutOfBudget): "outcome".</summary>
    public static EpisodeInfoKey<string> Outcome { get; } = new("outcome");

    /// <summary>The tasks left out because their setup failed, comma-separated (only when there are some): "broken_tasks".</summary>
    public static EpisodeInfoKey<string> BrokenTasks { get; } = new("broken_tasks");
}

/// <summary>
/// The coding rewards, read from the
/// <c>coding</c> environment's info (<see cref="CodingInfo"/>), combined with weights in its reward expression
/// ("tests-passed:1,rounds:1,tool-errors:1"):
/// <list type="bullet">
/// <item><see cref="TestsPassed"/>: 1 when every verification command passed, else 0.</item>
/// <item><see cref="VerifyFraction"/>: the share of the verification commands that passed (in order, up to the first
/// failure: a build passed and its tests failed is 0.5 of two).</item>
/// <item><see cref="RoundsPenalty"/>: −<c>penalty</c> (0.01) per reply past <c>free</c> (0).</item>
/// <item><see cref="ToolErrorsPenalty"/>: −<c>penalty</c> (0.05) per tool call that failed.</item>
/// </list>
/// </summary>
public static class CodingRewards
{
    /// <summary>1 when the tests pass.</summary>
    public const string TestsPassed = "tests-passed";

    /// <summary>The share of the verification commands that pass.</summary>
    public const string VerifyFraction = "verify-fraction";

    /// <summary>A penalty per round.</summary>
    public const string RoundsPenalty = "rounds";

    /// <summary>A penalty per failed tool call.</summary>
    public const string ToolErrorsPenalty = "tool-errors";

    /// <summary>The four rewards.</summary>
    public static IReadOnlyList<IRewardFunction> All { get; } = [new TestsPassedReward(), new VerifyFractionReward(), new RoundsReward(), new ToolErrorsReward()];

    // A whole number the coding environment reported; an input without it is refused, naming the environment.
    private static int Count(string reward, RewardInput input, EpisodeInfoKey<int> key) =>
        input.Info is { } info && info.TryGet(key, out int value) && value >= 0 ? value
        : throw new ArgumentException($"The reward {reward} reads '{key.Name}' from the coding environment's info (Idrak.Reinforcement.Plugins.Coding); this answer has none.");

    private static bool Flag(string reward, RewardInput input, EpisodeInfoKey<bool> key) =>
        input.Info is { } info && info.TryGet(key, out bool value) ? value
        : throw new ArgumentException($"The reward {reward} reads '{key.Name}' from the coding environment's info (Idrak.Reinforcement.Plugins.Coding); this answer has none.");

    // The options by key the contract still passes: a reward's options are its constructor's, so every key is one it does
    // not take.
    private static void NoOptions(string reward, IReadOnlyDictionary<string, string>? options)
    {
        if (options is { Count: > 0 })
        {
            throw new ArgumentException($"The reward {reward} takes its options as constructor parameters, not by key (given '{string.Join("', '", options.Keys)}').", nameof(options));
        }
    }

    // A reward's number options by key (a run's expression gives them as term.key): each key one of `keys`, its value a
    // finite number; the others refused naming them. `values` holds the constructor's values, replaced where given.
    private static void Numbers(string reward, IReadOnlyDictionary<string, string>? options, ReadOnlySpan<string> keys, Span<float> values)
    {
        foreach (var (key, text) in options ?? (IEnumerable<KeyValuePair<string, string>>)[])
        {
            int at = keys.IndexOf(key);
            if (at < 0)
            {
                throw new ArgumentException($"The reward {reward} takes no option '{key}' (it takes {string.Join(", ", keys.ToArray())}).", nameof(options));
            }

            values[at] = float.TryParse(text, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out float v) && float.IsFinite(v)
                ? v
                : throw new ArgumentException($"The reward {reward}'s option '{key}' takes a number, not '{text}'.", nameof(options));
        }
    }

    private static ValueTask<float[]> Score(IReadOnlyList<RewardInput> inputs, CancellationToken cancellationToken, Func<RewardInput, float> score)
    {
        ArgumentNullException.ThrowIfNull(inputs);
        cancellationToken.ThrowIfCancellationRequested();
        var scores = new float[inputs.Count];
        for (int i = 0; i < scores.Length; i++)
        {
            scores[i] = score(inputs[i] ?? throw new ArgumentException("An input is null.", nameof(inputs)));
        }

        return ValueTask.FromResult(scores);
    }

    private sealed class TestsPassedReward : IRewardFunction
    {
        public string Name => TestsPassed;

        public ValueTask<float[]> ScoreAsync(IReadOnlyList<RewardInput> inputs, IReadOnlyDictionary<string, string>? options = null, CancellationToken cancellationToken = default)
        {
            NoOptions(Name, options);
            return Score(inputs, cancellationToken, input => Flag(Name, input, CodingInfo.VerifyPassed) ? 1f : 0f);
        }
    }

    private sealed class VerifyFractionReward : IRewardFunction
    {
        public string Name => VerifyFraction;

        public ValueTask<float[]> ScoreAsync(IReadOnlyList<RewardInput> inputs, IReadOnlyDictionary<string, string>? options = null, CancellationToken cancellationToken = default)
        {
            NoOptions(Name, options);
            return Score(inputs, cancellationToken, input =>
            {
                int commands = Count(Name, input, CodingInfo.VerifyCommands), passed = Count(Name, input, CodingInfo.VerifyPassedCommands);
                return commands == 0 ? (Flag(Name, input, CodingInfo.VerifyPassed) ? 1f : 0f) : (float)Math.Min(passed, commands) / commands;
            });
        }
    }

    // −penalty (0.01) per reply of the coding agent past free (0); the options penalty and free (a run's rounds.penalty, rounds.free).
    private sealed class RoundsReward(float penalty = 0.01f, float free = 0f) : IRewardFunction
    {
        public string Name => RoundsPenalty;

        public ValueTask<float[]> ScoreAsync(IReadOnlyList<RewardInput> inputs, IReadOnlyDictionary<string, string>? options = null, CancellationToken cancellationToken = default)
        {
            Span<float> given = [penalty, free];
            Numbers(Name, options, ["penalty", "free"], given);
            float p = given[0], f = given[1];
            return Score(inputs, cancellationToken, input => -p * Math.Max(0f, Count(Name, input, CodingInfo.Rounds) - f));
        }
    }

    // −penalty (0.05) per tool call of the coding agent that failed; the option penalty (a run's tool-errors.penalty).
    private sealed class ToolErrorsReward(float penalty = 0.05f) : IRewardFunction
    {
        public string Name => ToolErrorsPenalty;

        public ValueTask<float[]> ScoreAsync(IReadOnlyList<RewardInput> inputs, IReadOnlyDictionary<string, string>? options = null, CancellationToken cancellationToken = default)
        {
            Span<float> given = [penalty];
            Numbers(Name, options, ["penalty"], given);
            float p = given[0];
            return Score(inputs, cancellationToken, input => -p * Count(Name, input, CodingInfo.ToolErrors));
        }
    }
}
