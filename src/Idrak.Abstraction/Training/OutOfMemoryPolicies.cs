// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using Idrak.Abstraction.Diagnostics;

namespace Idrak.Abstraction.Training;

/// <summary>A training step that ran out of memory, as an <see cref="IOutOfMemoryPolicy"/> sees it.</summary>
/// <param name="Error">The allocation failure (<see cref="OutOfMemoryPolicies.IsAllocationFailure"/>).</param>
/// <param name="Samples">The step's samples.</param>
/// <param name="Parts">The parts the step was cut into when it failed (1: whole).</param>
/// <param name="Attempt">How many times this step has failed so far (1 on the first failure).</param>
/// <param name="Where">The trainer that failed ("Trainer", or a trainer's own name).</param>
public sealed record OutOfMemoryFailure(Exception Error, int Samples, int Parts, int Attempt, string Where);

/// <summary>
/// What a training step does when it runs out of memory (<see cref="OutOfMemoryPolicies"/>): into how many parts the
/// step's samples are cut for the next attempt, their gradients added up so the step's update is the whole step's; or none,
/// and the failure reaches the caller. A trainer asks it after each failure of a step, with the parts it failed in.
/// </summary>
public interface IOutOfMemoryPolicy
{
    /// <summary>The parts the next attempt cuts the step into (more than <see cref="OutOfMemoryFailure.Parts"/>), or 0 to give up: the failure is thrown.</summary>
    int NextParts(OutOfMemoryFailure failure);
}

/// <summary>
/// The out-of-memory policies of training steps. The library's: <see cref="Split"/> (the step cut in twice as many parts
/// after each failure, down to one sample a part) and <see cref="None"/> (no recovery), chosen by name with
/// <see cref="Of"/>; a trainer takes its policy from its options, else <see cref="EnvironmentVariable"/>
/// (IDRAK_OOM_POLICY), else <see cref="Split"/>. An allocation failure is told apart from
/// any other error by its type alone (<see cref="IsAllocationFailure"/>, rule 90), and every recovery is reported to
/// the
/// telemetry (<see cref="Report"/>, <see cref="OutOfMemoryRecovered"/>) by every trainer that recovers, whatever its
/// own way.
/// </summary>
public static class OutOfMemoryPolicies
{
    /// <summary>The step cut in twice as many parts after each failure, down to one sample a part (the library's default).</summary>
    public const string Split = "split";

    /// <summary>No recovery: the failure reaches the caller.</summary>
    public const string None = "none";

    /// <summary>The variable a trainer's policy comes from when its options set none: "IDRAK_OOM_POLICY".</summary>
    public const string EnvironmentVariable = "IDRAK_OOM_POLICY";

    /// <summary>The policy named by <see cref="EnvironmentVariable"/>, or <see cref="Split"/> when it is not set.</summary>
    public static string DefaultName => Environment.GetEnvironmentVariable(EnvironmentVariable) is { } name && name.Trim().Length > 0 ? name.Trim() : Split;

    private static readonly SplitPolicy SplitKind = new();
    private static readonly NonePolicy NoneKind = new();

    /// <summary>The library's policy <paramref name="name"/> (split or none, case ignored).</summary>
    /// <exception cref="ArgumentException">Another name: not registered, the message naming the two.</exception>
    public static IOutOfMemoryPolicy Of(string name)
    {
        ArgumentNullException.ThrowIfNull(name);
        return string.Equals(name, Split, StringComparison.OrdinalIgnoreCase) ? SplitKind
            : string.Equals(name, None, StringComparison.OrdinalIgnoreCase) ? NoneKind
            : throw new ArgumentException($"The out-of-memory policy '{name}' is not registered (the library's: {Split}, {None}).", nameof(name));
    }

    /// <summary>
    /// Whether <paramref name="error"/> is an allocation failure, by its type: the library's <see cref="ResourceLimitExceededException"/>
    /// (a device's memory, or a limit set on <see cref="ComputeResources"/>) or the runtime's <see cref="OutOfMemoryException"/>
    /// (host memory); an <see cref="AggregateException"/> (work spread over threads) when every error inside it is one.
    /// </summary>
    public static bool IsAllocationFailure(Exception? error) => error switch
    {
        ResourceLimitExceededException or OutOfMemoryException => true,
        AggregateException aggregate => aggregate.InnerExceptions.Count > 0 && aggregate.InnerExceptions.All(IsAllocationFailure),
        _ => false,
    };

    /// <summary>Reports a recovery to the telemetry (<see cref="TelemetryLevel.Devices"/>, which the built-in loggers always show).</summary>
    public static void Report(in OutOfMemoryRecovered recovered) => Telemetry.OutOfMemoryRecovered(in recovered);
}

internal sealed class SplitPolicy : IOutOfMemoryPolicy
{
    public string Name => OutOfMemoryPolicies.Split;

    public int NextParts(OutOfMemoryFailure failure) => failure.Parts >= failure.Samples ? 0 : Math.Min(failure.Samples, Math.Max(2, failure.Parts * 2));
}

internal sealed class NonePolicy : IOutOfMemoryPolicy
{
    public string Name => OutOfMemoryPolicies.None;

    public int NextParts(OutOfMemoryFailure failure) => 0;
}
