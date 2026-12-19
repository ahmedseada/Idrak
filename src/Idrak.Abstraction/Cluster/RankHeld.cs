// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Abstraction.Cluster;

/// <summary>
/// Collectives that keep the pieces of a run a rank's trainer and its gradient synchronisation share, as fields of their
/// own (no table): the stop agreement whose flag the synchronisation carries in its gradient header, and the steering
/// whose boundaries take over from the step gate. A provider that makes one (a stop agreement's, a steering's) keeps it
/// here and hands back the same one for the same collectives. Idrak.Network's collectives and Idrak.Cluster's simulated
/// ranks hold them.
/// </summary>
public interface IRankHeld
{
    /// <summary>The ranks' stop agreement over these collectives, once made; null before.</summary>
    IStopAgreement? StopAgreement { get; set; }

    /// <summary>The steering a trainer took over these collectives, once made; null while nothing steers the rank.</summary>
    IRunSteering? Steering { get; set; }
}
