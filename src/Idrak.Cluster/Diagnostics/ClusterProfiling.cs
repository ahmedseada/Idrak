// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Cluster.Diagnostics;

/// <summary>
/// Idrak.Cluster's profile probe, for a profile's options to hand over (<see cref="ProfileOptions.Added"/>): "cluster",
/// a simulated cluster's ranks, steps and virtual clock during a run.
/// </summary>
public static class ClusterProfiling
{
    /// <summary>The "cluster" probe.</summary>
    public static IProfileProbe Probe { get; } = new ClusterProbe();
}
