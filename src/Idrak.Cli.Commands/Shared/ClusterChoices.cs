// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Cluster;

namespace Idrak.Cli.Shared;

/// <summary>
/// What the tool's cluster runs are built from: Idrak.Network's built-ins, then Idrak.Cluster's
/// (<see cref="ClusterProviders.Join"/>), handed over in every cluster command's options and at a rank process's entry, so
/// the names a run gives (<c>IDRAK_CLUSTER_TRANSPORT</c>, <c>IDRAK_CLUSTER_COLLECTIVE</c>, a topology file's links and
/// failures, ...) pick among them.
/// </summary>
internal static class ClusterChoices
{
    /// <summary>The providers the tool hands every cluster run.</summary>
    public static IClusterProviders Providers { get; } = ClusterProviders.Join(Idrak.Networking.NetworkProviders.Library, Idrak.Cluster.SimulationProviders.Library);

    /// <summary>The cluster options the environment sets, with the machine's device kinds and the tool's providers.</summary>
    /// <exception cref="ArgumentException">A cluster variable that does not parse.</exception>
    public static ClusterOptions FromEnvironment() =>
        ClusterOptions.FromEnvironment() with { DeviceKinds = Commands.Health.Machine.Kinds, Providers = Providers };
}
