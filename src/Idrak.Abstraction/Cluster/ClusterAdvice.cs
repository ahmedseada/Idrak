// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Abstraction.Cluster;

/// <summary>
/// What a data-parallel run measured over its first warm steps (plan 23, decision 4): the subject an
/// <see cref="Diagnostics.ISettingAdvisor"/> is asked about (<see cref="Diagnostics.AdviceSituation.Subject"/>) when a
/// gradient synchronisation has timed its steps; the library's "cluster" advisor (Idrak.Network) suggests from it how to
/// send less (local SGD, gradient accumulation, the bucket size, top-k, the hierarchical collective).
/// Every time is the mean over the measured steps and the ranks; on a simulated transport the network's times are the
/// virtual clock's, the rest the wall's.
/// </summary>
/// <param name="Options">The run's cluster settings.</param>
/// <param name="Sync">The gradient synchronisation ("all-reduce", "sharded", …).</param>
/// <param name="Collective">The collective algorithm ("ring", "hierarchical", …).</param>
/// <param name="Compression">The buckets' compression ("none", "top-k", …).</param>
/// <param name="WorldSize">The ranks of the step's group.</param>
/// <param name="Nodes">The topology's nodes (machines), or 1 when the collectives do not say.</param>
/// <param name="Steps">The warm steps measured on a rank (the first, cold step left out, and the steps that ran a tuning: <see cref="ColdSteps"/>); 0 when the advisor reached <see cref="ClusterOptions.SuggestMaxSteps"/> with none.</param>
/// <param name="Step">A step's time: its wall time with the network time it waited for counted as the cluster's (the virtual clock's on a simulated transport).</param>
/// <param name="Exposed">The network time a step waited for after its backward pass.</param>
/// <param name="Network">The network time of a step's gradient reduction, whether or not the backward pass hid it.</param>
/// <param name="Backward">A step's backward pass (zero when the trainer gave no overlap scope).</param>
/// <param name="GradientBytes">The gradient bytes a step reduces, before compression.</param>
/// <param name="BucketBytes">The bytes of a bucket.</param>
/// <param name="Buckets">The buckets a step reduces.</param>
/// <param name="Simulated">Whether the network's times are a simulated transport's virtual clock.</param>
public sealed record ClusterStepMeasure(ClusterOptions Options, string Sync, string Collective, string Compression, int WorldSize, int Nodes, int Steps,
    TimeSpan Step, TimeSpan Exposed, TimeSpan Network, TimeSpan Backward, long GradientBytes, long BucketBytes, int Buckets, bool Simulated)
{
    /// <summary>The share of a step spent waiting on the network (<see cref="Exposed"/> over <see cref="Step"/>), from 0 to 1.</summary>
    public double Share => Step > TimeSpan.Zero ? Math.Clamp(Exposed / Step, 0, 1) : 0;

    /// <summary>A step's time apart from the network it waited for (<see cref="Step"/> less <see cref="Exposed"/>).</summary>
    public TimeSpan Compute => Step > Exposed ? Step - Exposed : TimeSpan.Zero;

    /// <summary>
    /// The cold steps measured on a rank, reported apart and not used for the figures above: steps during which a device of
    /// the process ran a tuning (<c>Backend.TuningMeasurements</c> moved, rule 76).
    /// </summary>
    public int ColdSteps { get; init; }

    /// <summary>A cold step's time (the mean over the cold steps and the ranks), measured as <see cref="Step"/> is; zero without one.</summary>
    public TimeSpan ColdStep { get; init; }
}

/// <summary>
/// A transport whose run keeps a record a replay reproduces (a simulated transport's event log, plan 23, C3): the cluster
/// advisor reports to it the decisions its measurement took (<see cref="ClusterOptions.SuggestDecisions"/>), so a replay
/// from the record takes them at the same steps and its clocks are the run's.
/// </summary>
public interface IAdviceRecord
{
    /// <summary>This rank's advisor ended its measurement after <paramref name="decisions"/> decisions, one figures' collective each.</summary>
    void AdviceDecided(int decisions);
}
