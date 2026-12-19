// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Networking.Diagnostics;

/// <summary>
/// Idrak.Network's profile probe, for a profile's options to hand over (<see cref="ProfileOptions.Added"/>): "network",
/// what a cluster's collectives and transports sent and waited for during a run.
/// </summary>
public static class NetworkProfiling
{
    /// <summary>The "network" probe.</summary>
    public static IProfileProbe Probe { get; } = new NetworkProbe();
}
