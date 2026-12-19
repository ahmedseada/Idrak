// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;

namespace Idrak.Abstraction.Cluster;

/// <summary>
/// Picks the transport for each pair of ranks from those available between them (plan 23). The choice is published as
/// <c>TransportChosen</c> once per pair; <see cref="ClusterOptions.Transport"/> forces one.
/// </summary>
public interface ITransportSelector
{
    /// <summary>The selector's name ("fastest"), what <see cref="ClusterOptions.Selector"/> names.</summary>
    string Name { get; }

    /// <summary>One line for listings.</summary>
    string Summary { get; }

    /// <summary>
    /// The transport (its name) for ranks <paramref name="rankA"/> and <paramref name="rankB"/>,
    /// from <paramref name="available"/> (each transport's answer for the pair), with the reason logged.
    /// </summary>
    /// <exception cref="NotSupportedException">None of them can join the pair; the message lists each one's
    /// reason.</exception>
    (string Transport, string Reason) Choose(int rankA, int rankB, IClusterTopology topology, IReadOnlyList<TransportAvailability> available);
}

/// <summary>
/// The transport joining each pair of ranks of a group (plan 23, phase C3), made once when the group starts: every
/// transport handed over (<see cref="ClusterOptions.Providers"/>) says whether it can join the pair here
/// (<see cref="ITransportProvider.Availability"/>), and the selector <see cref="ClusterOptions.Selector"/> names picks among
/// them, so different pairs may use different pipes (peer copies inside a machine, TCP between machines). A transport
/// <see cref="ClusterOptions.Transport"/> forces wins over the selector for every pair it can join. Each choice is
/// published once per pair as <see cref="TransportChosen"/>.
/// </summary>
public sealed class TransportPlan
{
    private readonly (string Transport, string Reason)[] _pairs;

    private TransportPlan(int worldSize, (string, string)[] pairs, IReadOnlyList<string> used)
    {
        WorldSize = worldSize;
        _pairs = pairs;
        Used = used;
    }

    /// <summary>The number of ranks.</summary>
    public int WorldSize { get; }

    /// <summary>The transports the plan uses, in the order of their first pair.</summary>
    public IReadOnlyList<string> Used { get; }

    /// <summary>The one transport every pair uses, or null when pairs use different ones (or there is no pair).</summary>
    public string? Single => Used.Count == 1 ? Used[0] : null;

    /// <summary>The transport joining <paramref name="rankA"/> and <paramref name="rankB"/> (either order), and why.</summary>
    /// <exception cref="ArgumentOutOfRangeException">Not two different ranks of the group.</exception>
    public (string Transport, string Reason) this[int rankA, int rankB] => _pairs[Index(rankA, rankB)];

    /// <summary>
    /// Plans every pair of <paramref name="topology"/> under <paramref name="options"/> and publishes each choice once
    /// (<see cref="Telemetry.TransportChosen"/>, at <see cref="TelemetryLevel.Network"/>).
    /// </summary>
    /// <exception cref="NotSupportedException">
    /// The forced transport or the selector is not handed over (not registered, <see cref="ClusterOptions.Providers"/>); the forced transport cannot join a pair (the message names the
    /// pair and the transport's reason); or no transport can join a pair (the selector names each one's reason).
    /// </exception>
    public static TransportPlan Make(IClusterTopology topology, ClusterOptions options)
    {
        ArgumentNullException.ThrowIfNull(topology);
        ArgumentNullException.ThrowIfNull(options);
        if (topology is ClusterTopology { Resolved: false } named)
        {
            topology = named.Resolve(options.Providers);                 // its links as profiles, through the providers handed over
        }

        int world = topology.WorldSize;
        bool auto = string.Equals(options.Transport, "auto", StringComparison.OrdinalIgnoreCase);
        var forced = auto ? null : ClusterProviders.Transport(options.Providers, options.Transport);
        var selector = auto ? ClusterProviders.Selector(options.Providers, options.Selector) : null;
        IReadOnlyList<ITransportProvider> providers = auto ? options.Providers.Transports : [];
        var answers = new TransportAvailability[providers.Count];
        var pairs = new (string, string)[checked(world * (world - 1) / 2)];
        var used = new List<string>();
        bool publish = Telemetry.IsEnabled(TelemetryLevel.Network);
        for (int a = 0; a < world; a++)
        {
            var context = new ClusterContext(topology, a, options);
            for (int b = a + 1; b < world; b++)
            {
                (string Transport, string Reason) choice;
                if (forced is not null)
                {
                    var answer = forced.Availability(context, b);
                    choice = answer.Available
                        ? (forced.Name, $"forced by the options (IDRAK_CLUSTER_TRANSPORT): {answer.Reason}")
                        : throw new NotSupportedException($"Transport '{forced.Name}' is forced (ClusterOptions.Transport, IDRAK_CLUSTER_TRANSPORT) but cannot join ranks {a} and {b}: {answer.Reason}.");
                }
                else
                {
                    for (int i = 0; i < providers.Count; i++)
                    {
                        answers[i] = providers[i].Availability(context, b);
                    }

                    choice = selector!.Choose(a, b, topology, answers);
                }

                pairs[Index(world, a, b)] = choice;
                if (!used.Contains(choice.Transport, StringComparer.OrdinalIgnoreCase))
                {
                    used.Add(choice.Transport);
                }

                if (publish)
                {
                    Telemetry.TransportChosen(new TransportChosen(a, b, choice.Transport, choice.Reason));
                }
            }
        }

        return new TransportPlan(world, pairs, used);
    }

    /// <summary>
    /// Connects <paramref name="context"/>'s rank as this plan joins it: over the one transport every pair uses, or, where
    /// pairs use different ones (shared memory inside a machine, TCP between machines), over each transport's carrier for
    /// the ranks its pairs join, routed per peer (<see cref="ITransportProvider.Carrier"/>). Every rank connects the
    /// carriers in the same order, so no rank waits on another in a circle. A collective's barrier and every message go to
    /// the transport of their pair.
    /// </summary>
    /// <exception cref="NotSupportedException">A transport the plan names is not handed over, or a network carrier's ranks leave out rank 0 (its coordinator).</exception>
    public ITransport Connect(ClusterContext context, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(context);
        if (context.Topology.WorldSize != WorldSize)
        {
            throw new ArgumentException($"The plan has {WorldSize} ranks; the context's topology {context.Topology.WorldSize}.", nameof(context));
        }

        if (Single is { } single)
        {
            return ClusterProviders.Transport(context.Options.Providers, single).Connect(context, cancellationToken);
        }

        return RoutedTransport.Connect(this, context, cancellationToken);
    }

    private int Index(int rankA, int rankB)
    {
        if (rankA == rankB || (uint)rankA >= (uint)WorldSize || (uint)rankB >= (uint)WorldSize)
        {
            throw new ArgumentOutOfRangeException(nameof(rankB), $"Ranks {rankA} and {rankB} are not two different ranks of 0 to {WorldSize - 1}.");
        }

        return Index(WorldSize, Math.Min(rankA, rankB), Math.Max(rankA, rankB));
    }

    // The pair (a, b), a < b, in row order of the upper triangle.
    private static int Index(int world, int a, int b) => (a * ((2 * world) - a - 1) / 2) + (b - a - 1);
}
