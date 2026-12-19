// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Cluster;

/// <summary>
/// Idrak.Cluster's built-ins, for a run's <see cref="ClusterOptions.Providers"/> (one fixed list each, in source): the
/// "sim" transport (an in-process simulated cluster's, its faults by the run's failure model), the built-in link profiles
/// (<see cref="BuiltInLinks"/>), the built-in failure models (<see cref="BuiltInFailures"/>) and "live" (<see cref="LiveFailures"/>),
/// the "shared" stop agreement and the in-process run control's steering. The command line joins them with Idrak.Network's
/// (<c>ClusterProviders.Join</c>).
/// </summary>
public static class SimulationProviders
{
    /// <summary>Idrak.Cluster's providers.</summary>
    public static ClusterProviders Library { get; } = new()
    {
        Transports = [new SimTransportProvider()],
        LinkProfiles = [.. BuiltInLinks.All()],
        FailureModels = [.. BuiltInFailures.Names.Select(n => BuiltInFailures.Create(n)), new LiveFailures()],
        StopAgreements = [new SharedStopAgreementProvider()],
        Steerings = [new InProcessSteeringProvider()],
    };
}
