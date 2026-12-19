// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Abstraction.Cluster;

/// <summary>
/// What a cluster run is built from, handed over by whoever starts it (the command line, an app, a test) in
/// <see cref="ClusterOptions.Providers"/>: the transports, transport selectors, collective algorithms, gradient
/// synchronisations, stop agreements, pipeline schedules, failure models, link profiles and run steerings the run may use,
/// and the advisors its measurements are asked of.
/// The options' names (<see cref="ClusterOptions.Transport"/>, <see cref="ClusterOptions.CollectiveFor"/>,
/// <see cref="ClusterOptions.GradientSyncName"/>, a topology file's link and failure names, ...) pick among them where the
/// run knows enough to choose, each list walked in order and each item asked by its own name. Idrak.Network and
/// Idrak.Cluster have their built-ins as fixed lists of their own; the library itself hands over none.
/// </summary>
public interface IClusterProviders
{
    /// <summary>The transports that may join a pair of ranks.</summary>
    IReadOnlyList<ITransportProvider> Transports { get; }

    /// <summary>The selectors that pick each pair's transport (<see cref="ClusterOptions.Selector"/>).</summary>
    IReadOnlyList<ITransportSelector> Selectors { get; }

    /// <summary>The collective algorithms (<see cref="ClusterOptions.CollectiveFor"/>).</summary>
    IReadOnlyList<ICollectivesProvider> Collectives { get; }

    /// <summary>The gradient synchronisations (<see cref="ClusterOptions.GradientSyncName"/>).</summary>
    IReadOnlyList<IGradientSyncProvider> GradientSyncs { get; }

    /// <summary>The ways ranks agree on a stop, the first that fits the run taken.</summary>
    IReadOnlyList<IStopAgreementProvider> StopAgreements { get; }

    /// <summary>The pipeline schedules (<see cref="ClusterOptions.Schedule"/>).</summary>
    IReadOnlyList<IPipelineSchedule> Schedules { get; }

    /// <summary>The failure models (<see cref="SimulationOptions.Failures"/>, a topology's failure names).</summary>
    IReadOnlyList<IFailureModel> FailureModels { get; }

    /// <summary>The link profiles a topology's links name.</summary>
    IReadOnlyList<ILinkProfile> LinkProfiles { get; }

    /// <summary>The ways a run is steered at its trainer's boundaries, the first that fits the run taken.</summary>
    IReadOnlyList<IRunSteeringProvider> Steerings { get; }

    /// <summary>The advisors a run's measurements are asked of (a cluster step's measure), each in turn, every one's suggestions published.</summary>
    IReadOnlyList<ISettingAdvisor> Advisors { get; }
}

/// <summary>
/// Lists of cluster providers (<see cref="IClusterProviders"/>), and the choice of one by its name among those handed over:
/// each list walked in order, each item asked by its own name (case ignored); a name none has is refused as not registered,
/// naming those handed over.
/// </summary>
public sealed record ClusterProviders : IClusterProviders
{
    /// <summary>None of anything: the library's own default (a cluster run then names what it lacks).</summary>
    public static ClusterProviders None { get; } = new();

    /// <inheritdoc />
    public IReadOnlyList<ITransportProvider> Transports { get; init; } = [];

    /// <inheritdoc />
    public IReadOnlyList<ITransportSelector> Selectors { get; init; } = [];

    /// <inheritdoc />
    public IReadOnlyList<ICollectivesProvider> Collectives { get; init; } = [];

    /// <inheritdoc />
    public IReadOnlyList<IGradientSyncProvider> GradientSyncs { get; init; } = [];

    /// <inheritdoc />
    public IReadOnlyList<IStopAgreementProvider> StopAgreements { get; init; } = [];

    /// <inheritdoc />
    public IReadOnlyList<IPipelineSchedule> Schedules { get; init; } = [];

    /// <inheritdoc />
    public IReadOnlyList<IFailureModel> FailureModels { get; init; } = [];

    /// <inheritdoc />
    public IReadOnlyList<ILinkProfile> LinkProfiles { get; init; } = [];

    /// <inheritdoc />
    public IReadOnlyList<IRunSteeringProvider> Steerings { get; init; } = [];

    /// <inheritdoc />
    public IReadOnlyList<ISettingAdvisor> Advisors { get; init; } = [];

    /// <summary>Every list of <paramref name="providers"/> joined in order: the first's items first in each.</summary>
    public static ClusterProviders Join(params IClusterProviders[] providers)
    {
        ArgumentNullException.ThrowIfNull(providers);
        return new()
        {
            Transports = [.. providers.SelectMany(p => p.Transports)],
            Selectors = [.. providers.SelectMany(p => p.Selectors)],
            Collectives = [.. providers.SelectMany(p => p.Collectives)],
            GradientSyncs = [.. providers.SelectMany(p => p.GradientSyncs)],
            StopAgreements = [.. providers.SelectMany(p => p.StopAgreements)],
            Schedules = [.. providers.SelectMany(p => p.Schedules)],
            FailureModels = [.. providers.SelectMany(p => p.FailureModels)],
            LinkProfiles = [.. providers.SelectMany(p => p.LinkProfiles)],
            Steerings = [.. providers.SelectMany(p => p.Steerings)],
            Advisors = [.. providers.SelectMany(p => p.Advisors)],
        };
    }

    /// <summary>The transport named <paramref name="name"/> among those handed over.</summary>
    /// <exception cref="NotSupportedException">None has the name (not registered): the message names those handed over.</exception>
    public static ITransportProvider Transport(IClusterProviders providers, string name) => Named(providers.Transports, t => t.Name, name, "transport");

    /// <summary>The transport selector named <paramref name="name"/> among those handed over.</summary>
    /// <exception cref="NotSupportedException">None has the name (not registered): the message names those handed over.</exception>
    public static ITransportSelector Selector(IClusterProviders providers, string name) => Named(providers.Selectors, s => s.Name, name, "transport selector");

    /// <summary>The collective algorithm named <paramref name="name"/> among those handed over.</summary>
    /// <exception cref="NotSupportedException">None has the name (not registered): the message names those handed over.</exception>
    public static ICollectivesProvider Collective(IClusterProviders providers, string name) => Named(providers.Collectives, c => c.Name, name, "collective algorithm");

    /// <summary>The gradient synchronisation named <paramref name="name"/> among those handed over.</summary>
    /// <exception cref="NotSupportedException">None has the name (not registered): the message names those handed over.</exception>
    public static IGradientSyncProvider GradientSync(IClusterProviders providers, string name) => Named(providers.GradientSyncs, s => s.Name, name, "gradient synchronisation");

    /// <summary>
    /// The stop agreement a run over <paramref name="collectives"/> uses among those handed over: the one
    /// <paramref name="name"/> names (<see cref="ClusterOptions.StopAgreement"/>), or for "auto" (and null) "shared" when the
    /// collectives' group can change from step to step (<see cref="IStepGroup"/>: an in-process simulated cluster's ranks)
    /// and it is handed over, else "all-reduce".
    /// </summary>
    /// <exception cref="NotSupportedException">The agreement is not handed over (not registered): the message names those handed over.</exception>
    public static IStopAgreementProvider StopAgreement(IClusterProviders providers, ICollectives collectives, string? name = null)
    {
        ArgumentNullException.ThrowIfNull(providers);
        ArgumentNullException.ThrowIfNull(collectives);
        if (name is not null && !string.Equals(name.Trim(), Idrak.Abstraction.Cluster.StopAgreements.Automatic, StringComparison.OrdinalIgnoreCase))
        {
            return Named(providers.StopAgreements, s => s.Name, name.Trim(), "stop agreement");
        }

        bool shared = false;
        foreach (var agreement in providers.StopAgreements)
        {
            shared |= string.Equals(agreement.Name, "shared", StringComparison.OrdinalIgnoreCase);
        }

        return Named(providers.StopAgreements, s => s.Name, collectives is IStepGroup && shared ? "shared" : "all-reduce", "stop agreement");
    }

    /// <summary>
    /// The steering of a trainer that pauses and stops at its own boundaries, over <paramref name="collectives"/> (null: a
    /// run in one process): the first handed over that steers the run, or null when none does (no run control, no control
    /// file).
    /// </summary>
    public static IRunSteering? Steering(IClusterProviders providers, ICollectives? collectives, ClusterOptions options)
    {
        ArgumentNullException.ThrowIfNull(providers);
        ArgumentNullException.ThrowIfNull(options);
        foreach (var provider in providers.Steerings)
        {
            if (provider.Create(collectives, options) is { } steering)
            {
                return steering;
            }
        }

        return null;
    }

    /// <summary>The pipeline schedule named <paramref name="name"/> among those handed over.</summary>
    /// <exception cref="NotSupportedException">None has the name (not registered): the message names those handed over.</exception>
    public static IPipelineSchedule Schedule(IClusterProviders providers, string name) => Named(providers.Schedules, s => s.Name, name, "pipeline schedule");

    /// <summary>The failure model named <paramref name="name"/> among those handed over.</summary>
    /// <exception cref="NotSupportedException">None has the name (not registered): the message names those handed over.</exception>
    public static IFailureModel FailureModel(IClusterProviders providers, string name) => Named(providers.FailureModels, f => f.Name, name, "failure model");

    /// <summary>
    /// The link profile <paramref name="name"/> names among those handed over: the one of that name, or the one named by
    /// the part before a rate suffix, with that rate (<c>direct-link-10g</c>; <see cref="Idrak.Abstraction.Cluster.LinkProfiles.TryParseRate"/>). A
    /// calibration of the name (<c>idrak cluster calibrate</c>, kept by <see cref="ClusterCache"/>) is applied over it.
    /// </summary>
    /// <exception cref="NotSupportedException">Neither is handed over (not registered): the message names those handed over.</exception>
    public static ILinkProfile LinkProfile(IClusterProviders providers, string name)
    {
        ArgumentNullException.ThrowIfNull(providers);
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        var profile = ProfileNamed(providers.LinkProfiles, name);
        if (profile is null)
        {
            int dash = name.LastIndexOf('-');
            if (dash > 0 && Idrak.Abstraction.Cluster.LinkProfiles.TryParseRate(name.AsSpan(dash + 1), out double bytesPerSecond) && ProfileNamed(providers.LinkProfiles, name[..dash]) is { } named)
            {
                profile = named.With(bandwidthBytesPerSecond: bytesPerSecond, name: name);
            }
        }

        return profile is null
            ? throw new NotSupportedException($"The link profile '{name}' is not registered (handed over: {(providers.LinkProfiles.Count == 0 ? "none" : string.Join(", ", providers.LinkProfiles.Select(p => p.Name)))}); "
                                              + "a name handed over may end in a rate (\"-10g\", \"-300m\").")
            : ClusterCache.Calibrated(name) is { } calibrated ? calibrated.Apply(profile) : profile;
    }

    // The profile of exactly that name (case ignored), or null.
    private static ILinkProfile? ProfileNamed(IReadOnlyList<ILinkProfile> profiles, string name)
    {
        foreach (var profile in profiles)
        {
            if (string.Equals(profile.Name, name, StringComparison.OrdinalIgnoreCase))
            {
                return profile;
            }
        }

        return null;
    }

    // The item of `list` whose own name is `name` (case ignored), else the refusal naming those handed over.
    private static T Named<T>(IReadOnlyList<T> list, Func<T, string> nameOf, string name, string what)
        where T : class
    {
        ArgumentNullException.ThrowIfNull(name);
        foreach (var item in list)
        {
            if (string.Equals(nameOf(item), name, StringComparison.OrdinalIgnoreCase))
            {
                return item;
            }
        }

        throw new NotSupportedException($"The {what} '{name}' is not registered (handed over: {(list.Count == 0 ? "none" : string.Join(", ", list.Select(nameOf)))}); "
                                        + "a run gets its providers in ClusterOptions.Providers (Idrak.Network's and Idrak.Cluster's built-ins, or one's own).");
    }
}
