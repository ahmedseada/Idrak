// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Networking.Collectives;
using Idrak.Networking.Selection;
using Idrak.Networking.Training;
using Idrak.Networking.Transports;

namespace Idrak.Networking;

/// <summary>
/// Idrak.Network's built-ins, for a run's <see cref="ClusterOptions.Providers"/> (one fixed list each, in source): the
/// "shared-memory", "pci-host", "nvlink", "p2p", "direct-link" and "tcp" transports, the "fastest" transport selector, the
/// "naive", "ring" and "hierarchical" collectives, the "all-reduce" (its compression by <see cref="ClusterOptions.CompressionName"/>),
/// "local-sgd" and "sharded" gradient synchronisations, the "gpipe" pipeline schedule, the "all-reduce" stop agreement and
/// the "control-file" run steering and the "cluster" setting advisor. The command line joins them with Idrak.Cluster's (<c>ClusterProviders.Join</c>).
/// </summary>
public static class NetworkProviders
{
    /// <summary>Idrak.Network's providers.</summary>
    public static ClusterProviders Library { get; } = new()
    {
        Transports = [new SharedMemoryProvider(), new PciHostProvider(), new NvlinkProvider(), new NvlinkProvider("p2p"), new DirectLinkProvider(), new TcpProvider()],
        Selectors = [new FastestSelector()],
        Collectives = [new NaiveProvider(), new RingProvider(), new HierarchicalProvider()],
        GradientSyncs = [new AllReduceSyncProvider(), new LocalSgdProvider(), new ShardedSyncProvider()],
        Schedules = [new GPipeSchedule()],
        StopAgreements = [new AllReduceStopAgreementProvider()],
        Steerings = [new ControlFileSteeringProvider()],
        Advisors = [new ClusterSettingAdvisor()],
    };
}
