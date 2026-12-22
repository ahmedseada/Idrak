// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Cluster.Abstractions;

namespace Idrak.Cluster;

/// <summary>One kind of link a topology uses, as this machine resolves it.</summary>
/// <param name="Between">Which ranks it joins ("desk ranks on cuda:0", "desk and mini").</param>
/// <param name="FirstRank">One rank it joins.</param>
/// <param name="SecondRank">Another.</param>
/// <param name="Link">The profile's name.</param>
/// <param name="BandwidthBytesPerSecond">Its bandwidth (0: not known; give a rate or measure it).</param>
/// <param name="Latency">Its latency.</param>
/// <param name="Source">Where the figures come from ("measured on cuda:0", "the name's rate", "none").</param>
public sealed record TopologyLink(string Between, int FirstRank, int SecondRank, string Link, double BandwidthBytesPerSecond, TimeSpan Latency, string Source);

/// <summary>How two ranks are joined (<see cref="TopologyPair.Kind"/>).</summary>
public enum TopologyPairKind
{
    /// <summary>Two ranks on one device of one node: a copy inside one memory.</summary>
    SameDevice,

    /// <summary>Different devices of one node: the topology's intra-node link.</summary>
    InsideNode,

    /// <summary>Two nodes: the topology's inter-node link.</summary>
    BetweenNodes,

    /// <summary>Two nodes with a link of their own (an override: a cable that skips the switch).</summary>
    Override,
}

/// <summary>One pair of ranks of a topology and its link as this machine resolves it (plan 23, phase C9: the dashboard's link matrix).</summary>
/// <param name="A">The lower rank.</param>
/// <param name="B">The higher rank.</param>
/// <param name="Link">The profile's name.</param>
/// <param name="BandwidthBytesPerSecond">Its bandwidth (0: not known).</param>
/// <param name="Latency">Its latency.</param>
/// <param name="Kind">How the two ranks are joined.</param>
public sealed record TopologyPair(int A, int B, string Link, double BandwidthBytesPerSecond, TimeSpan Latency, TopologyPairKind Kind);

/// <summary>One phase of an all-reduce as <see cref="TopologyInspection.PredictPhases"/> plays it.</summary>
/// <param name="Name">What the phase does ("reduce-scatter inside each node").</param>
/// <param name="Where">Which ranks take part, in a line.</param>
/// <param name="Links">The links its messages cross, by profile name, slowest first.</param>
/// <param name="Time">The network time it adds to the slowest rank's clock.</param>
public sealed record AllReducePhase(string Name, string Where, IReadOnlyList<string> Links, TimeSpan Time);

/// <summary>
/// What <c>idrak cluster inspect</c> shows of a topology (plan 23): each kind of link it uses with its figures as this
/// machine resolves them (measured links measured here), and the network time an all-reduce would take on it, played on
/// the <see cref="VirtualClock"/> without moving any data.
/// </summary>
public static class TopologyInspection
{
    /// <summary>One entry per pair of nodes (and per kind of pair inside a node) the topology joins.</summary>
    public static IReadOnlyList<TopologyLink> Links(IClusterTopology topology, IDeviceKinds? kinds = null)
    {
        ArgumentNullException.ThrowIfNull(topology);
        int nodes = topology.Nodes.Count;
        var seen = new bool[nodes * nodes * 3];                    // by (node a, node b, kind): each kind of pair once
        var links = new List<TopologyLink>();
        for (int a = 0; a < topology.WorldSize; a++)
        {
            for (int b = a + 1; b < topology.WorldSize; b++)
            {
                var (na, la) = topology.Place(a);
                var (nb, lb) = topology.Place(b);
                string deviceA = topology.Nodes[na].Devices[la].Device, deviceB = topology.Nodes[nb].Devices[lb].Device;
                int kind = na != nb ? 0 : string.Equals(deviceA, deviceB, StringComparison.OrdinalIgnoreCase) ? 1 : 2;
                ref bool once = ref seen[(((na * nodes) + nb) * 3) + kind];
                if (once)
                {
                    continue;
                }

                once = true;

                var declared = topology.Link(a, b);
                var link = Resolve(declared, deviceA, kinds);
                string between = kind switch
                {
                    0 => $"{topology.Nodes[na].Name} and {topology.Nodes[nb].Name}",
                    1 => $"{topology.Nodes[na].Name} ranks on {deviceA}",
                    _ => $"{topology.Nodes[na].Name} devices",
                };
                string source = ClusterCache.Calibrated(declared.Name) is { } calibrated
                    ? string.Create(System.Globalization.CultureInfo.InvariantCulture,
                        $"calibrated {calibrated.Calibrated:yyyy-MM-dd} ({calibrated.Samples} transfers, residual {calibrated.Residual * 1e6:F1} us{(calibrated.AdapterBytesPerSecond > 0 ? ", one adapter shared by a machine's ranks" : "")})")
                    : declared is IDeviceMeasuredLink ? $"measured on {deviceA}" : link.BandwidthBytesPerSecond > 0 ? "the name's rate or the link's profile" : "none: give a rate";
                links.Add(new TopologyLink(between, a, b, link.Name, link.BandwidthBytesPerSecond, link.Latency, source));
            }
        }

        return links;
    }

    /// <summary>
    /// Every pair of ranks (a lower than b) with its link as this machine resolves it (measured links measured here, once a
    /// device), and how the two are joined.
    /// </summary>
    public static IReadOnlyList<TopologyPair> Pairs(IClusterTopology topology, IDeviceKinds? kinds = null)
    {
        ArgumentNullException.ThrowIfNull(topology);
        var overrides = topology is IOverridingTopology overriding ? overriding.Overrides : [];
        var pairs = new List<TopologyPair>(topology.WorldSize * (topology.WorldSize - 1) / 2);
        for (int a = 0; a < topology.WorldSize; a++)
        {
            for (int b = a + 1; b < topology.WorldSize; b++)
            {
                var (na, la) = topology.Place(a);
                var (nb, lb) = topology.Place(b);
                string deviceA = topology.Nodes[na].Devices[la].Device;
                var link = Resolve(topology.Link(a, b), deviceA, kinds);
                string nameA = topology.Nodes[na].Name, nameB = topology.Nodes[nb].Name;
                var kind = na == nb
                    ? string.Equals(deviceA, topology.Nodes[nb].Devices[lb].Device, StringComparison.OrdinalIgnoreCase) ? TopologyPairKind.SameDevice : TopologyPairKind.InsideNode
                    : overrides.Any(o => (o.A.Equals(nameA, StringComparison.OrdinalIgnoreCase) && o.B.Equals(nameB, StringComparison.OrdinalIgnoreCase))
                                         || (o.A.Equals(nameB, StringComparison.OrdinalIgnoreCase) && o.B.Equals(nameA, StringComparison.OrdinalIgnoreCase)))
                        ? TopologyPairKind.Override : TopologyPairKind.BetweenNodes;
                pairs.Add(new TopologyPair(a, b, link.Name, link.BandwidthBytesPerSecond, link.Latency, kind));
            }
        }

        return pairs;
    }

    /// <summary>
    /// The phases of an all-reduce of <paramref name="bytes"/> with <paramref name="algorithm"/> on
    /// <paramref name="topology"/>, played on one virtual clock as <see cref="PredictAllReduce"/> plays it (the same messages):
    /// ring's reduce-scatter and all-gather around the ring; naive's gather to rank 0 and its sends back; hierarchical's
    /// reduce-scatter inside each node, its ring across the nodes on the shards, and its all-gather inside each node. Each
    /// phase's time is what it adds to the slowest rank's clock, so the times add up to the prediction.
    /// </summary>
    /// <exception cref="NotSupportedException">An algorithm this method cannot play.</exception>
    /// <exception cref="InvalidOperationException">A link the play crosses has no known bandwidth.</exception>
    public static IReadOnlyList<AllReducePhase> PredictPhases(IClusterTopology topology, string algorithm, long bytes, int? seed = null, long? chunkBytes = null, IDeviceKinds? kinds = null)
    {
        var phases = new List<AllReducePhase>();
        Predict(topology, algorithm, bytes, seed, chunkBytes, phases, kinds);
        return phases;
    }

    /// <summary>The collective algorithms <see cref="PredictAllReduce"/> plays.</summary>
    public static IReadOnlyList<string> Playable { get; } = ["ring", "naive", "hierarchical"];

    /// <summary>
    /// The network time an all-reduce of <paramref name="bytes"/> (float32 values) takes on <paramref name="topology"/> with
    /// <paramref name="algorithm"/> ("ring", "naive" or "hierarchical"), played on a fresh virtual clock without moving any
    /// data: the slowest rank's time. The play sends what the algorithm sends, message for message (the same pieces, tags,
    /// message numbers and chunks of <paramref name="chunkBytes"/>, null: one message a piece, as
    /// <see cref="ClusterOptions.ChunkBytes"/> unset), so it equals an in-process run's simulated time with no faults.
    /// </summary>
    /// <exception cref="NotSupportedException">An algorithm this method cannot play.</exception>
    /// <exception cref="InvalidOperationException">A link the play crosses has no known bandwidth.</exception>
    public static TimeSpan PredictAllReduce(IClusterTopology topology, string algorithm, long bytes, int? seed = null, long? chunkBytes = null, IDeviceKinds? kinds = null) =>
        Predict(topology, algorithm, bytes, seed, chunkBytes, null, kinds);

    private static TimeSpan Predict(IClusterTopology topology, string algorithm, long bytes, int? seed, long? chunkBytes, List<AllReducePhase>? phases, IDeviceKinds? kinds)
    {
        ArgumentNullException.ThrowIfNull(topology);
        ArgumentNullException.ThrowIfNull(algorithm);
        ArgumentOutOfRangeException.ThrowIfNegative(bytes);
        long values = (bytes + sizeof(float) - 1) / sizeof(float);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(values, (long)int.MaxValue, nameof(bytes));
        int world = topology.WorldSize;
        var devices = Enumerable.Range(0, world).Select(r =>
        {
            var (node, local) = topology.Place(r);
            return topology.Nodes[node].Devices[local].Device;
        }).ToArray();
        var play = new Play(new VirtualClock(world, (a, b) => Resolve(topology.Link(a, b), devices[a], kinds), seed ?? topology.Simulation.Seed), chunkBytes)
        {
            Phases = phases,
            LinkOf = (a, b) => Resolve(topology.Link(a, b), devices[a], kinds),
        };
        if (world > 1)
        {
            switch (algorithm.ToLowerInvariant())
            {
                case "ring":
                    play.Ring([.. Enumerable.Range(0, world)], (int)values, RingPath(world));
                    break;
                case "naive":
                    play.Naive(world, (int)values);
                    break;
                case "hierarchical":
                    play.Hierarchical(topology, (int)values);
                    break;
                default:
                    throw new NotSupportedException($"Cannot play '{algorithm}' on the clock ({string.Join(", ", Playable)}).");
            }
        }

        return TimeSpan.FromSeconds(Enumerable.Range(0, world).Max(play.Clock.Now));
    }

    private static ILinkProfile Resolve(ILinkProfile link, string device, IDeviceKinds? kinds) => MeasuredLink.Resolve(link, device, kinds);

    private static string RingPath(int count) => count <= 6
        ? "rank " + string.Join(" → ", Enumerable.Range(0, count).Append(0))
        : $"rank 0 → 1 → … → {count - 1} → 0";

    // The algorithms of Idrak.Network's Collectives/Algorithms.cs and HierarchicalCollectives.cs, played on the clock: the
    // same pieces (ring's cut), the same tags (mirrored here; the two packages do not reference each other), each send
    // charged at the sender's time after what it received before it, as HostCollectives.Exchange interleaves chunks.
    private sealed class Play(VirtualClock clock, long? chunkBytes)
    {
        private const int NaiveToRoot = -1, NaiveFromRoot = -2, RingScatter = -11, RingGather = -12;
        private const int IntraScatter = -21, IntraGather = -22, CrossScatter = -23, CrossGather = -24;

        // HostCollectives' chunk: ChunkBytes, or what one array holds.
        private readonly long _chunk = Math.Clamp(chunkBytes ?? Array.MaxLength / 2, sizeof(float), Array.MaxLength / 2);
        // Each pair's next sequence number by its tag's slot ((from · world + to) · 8 + slot): the eight tags above.
        private readonly long[] _sequence = new long[clock.WorldSize * clock.WorldSize * 8];

        // The links a phase's messages crossed: each name once, in the order first crossed, with its last bandwidth.
        private readonly List<(string Name, double Bandwidth)> _crossed = [];
        private double _mark;

        public VirtualClock Clock => clock;

        // Where each phase goes, when the caller asks for phases; and the link a pair's messages cross.
        public List<AllReducePhase>? Phases { get; init; }

        public Func<int, int, ILinkProfile>? LinkOf { get; init; }

        public void Ring(int[] members, int values, string where)
        {
            Scatter(members, s => Size(values, members.Length, s), RingScatter);
            Phase("reduce-scatter around the ring", where);
            Gather(members, s => Size(values, members.Length, s), RingGather);
            Phase("all-gather around the ring", where);
        }

        // Ends a phase: what it added to the slowest rank's clock, and the links its messages crossed (slowest first).
        private void Phase(string name, string where)
        {
            if (Phases is null)
            {
                return;
            }

            double now = Enumerable.Range(0, clock.WorldSize).Max(clock.Now);
            Phases.Add(new AllReducePhase(name, where, [.. _crossed.OrderBy(c => c.Bandwidth).Select(c => c.Name)], TimeSpan.FromSeconds(Math.Max(0, now - _mark))));
            _mark = now;
            _crossed.Clear();
        }

        public void Naive(int world, int values)
        {
            long per = PerChunk();
            var arrivals = new List<(int Rank, Charged Charged)>();
            for (int r = 1; r < world; r++)
            {
                foreach (long chunk in Chunks(values, per))
                {
                    arrivals.Add((r, Send(r, 0, chunk, NaiveToRoot)));
                }
            }

            foreach (var (_, charged) in arrivals)                 // rank 0 takes them in rank order
            {
                clock.Arrive(0, charged.Arrives, charged.OwedTo);
            }

            Phase("every rank sends its values to rank 0", $"ranks 1 to {world - 1} → rank 0, summed in rank order");
            for (int r = 1; r < world; r++)
            {
                foreach (long chunk in Chunks(values, per))
                {
                    var charged = Send(0, r, chunk, NaiveFromRoot);
                    clock.Arrive(r, charged.Arrives, charged.OwedTo);
                }
            }

            Phase("rank 0 sends the sum to every rank", $"rank 0 → ranks 1 to {world - 1}");
        }

        public void Hierarchical(IClusterTopology topology, int values)
        {
            int nodes = topology.Nodes.Count;
            var ranks = Enumerable.Range(0, nodes).Select(n => topology.Ranks(n).ToArray()).ToArray();
            foreach (var mine in ranks)
            {
                Scatter(mine, s => Size(values, mine.Length, s), IntraScatter);
            }

            string inside = Inside(topology, ranks);
            Phase("reduce-scatter inside each node", inside);
            if (nodes > 1)
            {
                foreach (var (start, end, members) in Columns(ranks, values))
                {
                    int span = end - start;
                    Scatter(members, s => Size(span, nodes, s), CrossScatter);
                    Gather(members, s => Size(span, nodes, s), CrossGather);
                }

                Phase("ring across the nodes, one rank of each, on the shards",
                    $"{string.Join(" → ", topology.Nodes.Select(n => n.Name).Append(topology.Nodes[0].Name))}: each shard's owners");
            }

            foreach (var mine in ranks)
            {
                Gather(mine, s => Size(values, mine.Length, s), IntraGather);
            }

            Phase("all-gather inside each node", inside);
        }

        // Which nodes have ranks to reduce among themselves (a node of one rank skips the phases inside a node).
        private static string Inside(IClusterTopology topology, int[][] ranks)
        {
            var several = Enumerable.Range(0, ranks.Length).Where(n => ranks[n].Length > 1).ToList();
            return several.Count == 0 ? "every node has one rank: nothing to do inside a node"
                : string.Join("; ", several.Select(n => $"{topology.Nodes[n].Name}: ranks {string.Join(", ", ranks[n])}"))
                  + (several.Count < ranks.Length ? "; nodes of one rank skip it" : "");
        }

        // HierarchicalCollectives' columns for an all-reduce: split at every node's slice boundary, one owner per node.
        private static IEnumerable<(int Start, int End, int[] Members)> Columns(int[][] ranks, int values)
        {
            var bounds = new List<int> { 0, values };
            foreach (var mine in ranks)
            {
                for (int s = 0; s <= mine.Length; s++)
                {
                    bounds.Add(Offset(values, mine.Length, s));
                }
            }

            bounds.Sort();                                         // ascending, each bound once
            int distinct = 0;
            for (int i = 0; i < bounds.Count; i++)
            {
                if (distinct == 0 || bounds[i] != bounds[distinct - 1])
                {
                    bounds[distinct++] = bounds[i];
                }
            }

            bounds.RemoveRange(distinct, bounds.Count - distinct);

            int previous = -1;
            foreach (int bound in bounds)
            {
                if (previous >= 0 && bound > previous)
                {
                    int at = previous;
                    yield return (at, bound, [.. ranks.Select(mine => mine[SliceOf(at, values, mine.Length)])]);
                }

                previous = bound;
            }
        }

        // A ring's reduce-scatter: at step t the member at position q sends piece q - 1 - t (the play needs sizes only).
        private void Scatter(int[] members, Func<int, int> size, int tag)
        {
            for (int step = 0; step < members.Length - 1; step++)
            {
                int at = step;
                Exchange(members, q => size(Wrap(q - 1 - at, members.Length)), tag);
            }
        }

        // A ring's all-gather: at step t the member at position q sends piece q - t.
        private void Gather(int[] members, Func<int, int> size, int tag)
        {
            for (int step = 0; step < members.Length - 1; step++)
            {
                int at = step;
                Exchange(members, q => size(Wrap(q - at, members.Length)), tag);
            }
        }

        // One ring step: the member at position q sends values(q) to the next and takes the previous one's, chunk by chunk.
        private void Exchange(int[] members, Func<int, int> sending, int tag)
        {
            int m = members.Length;
            long per = PerChunk();
            var chunks = new long[m][];
            int most = 0;
            for (int q = 0; q < m; q++)
            {
                chunks[q] = [.. Chunks(sending(q), per)];
                most = Math.Max(most, chunks[q].Length);
            }

            var arrivals = new Charged[m];
            for (int k = 0; k < most; k++)
            {
                for (int q = 0; q < m; q++)
                {
                    if (k < chunks[q].Length)
                    {
                        arrivals[(q + 1) % m] = Send(members[q], members[(q + 1) % m], chunks[q][k], tag);
                    }
                }

                for (int q = 0; q < m; q++)
                {
                    if (k < chunks[(q - 1 + m) % m].Length)
                    {
                        clock.Arrive(members[q], arrivals[q].Arrives, arrivals[q].OwedTo);
                    }
                }
            }
        }

        private Charged Send(int from, int to, long bytes, int tag)
        {
            ref long sequence = ref _sequence[(((from * clock.WorldSize) + to) * 8) + Slot(tag)];
            if (Phases is not null && LinkOf is { } linkOf)
            {
                var link = linkOf(from, to);
                int crossed = _crossed.FindIndex(c => string.Equals(c.Name, link.Name, StringComparison.Ordinal));
                if (crossed >= 0)
                {
                    _crossed[crossed] = (link.Name, link.BandwidthBytesPerSecond);
                }
                else
                {
                    _crossed.Add((link.Name, link.BandwidthBytesPerSecond));
                }
            }

            return clock.Charge(from, to, bytes, tag, sequence++);
        }

        // A played tag's slot among the eight.
        private static int Slot(int tag) => tag switch
        {
            NaiveToRoot => 0,
            NaiveFromRoot => 1,
            RingScatter => 2,
            RingGather => 3,
            IntraScatter => 4,
            IntraGather => 5,
            CrossScatter => 6,
            CrossGather => 7,
            _ => throw new ArgumentOutOfRangeException(nameof(tag), tag, "the played all-reduce sends under its eight tags only"),
        };

        private long PerChunk() => Math.Max(1, _chunk / sizeof(float));

        // The bytes of each chunk of `values` float32 values (none: one empty message).
        private static IEnumerable<long> Chunks(int values, long per)
        {
            if (values == 0)
            {
                yield return 0;
                yield break;
            }

            for (long at = 0; at < values; at += per)
            {
                yield return Math.Min(per, values - at) * sizeof(float);
            }
        }

        private static int Offset(int length, int parts, int s) => (s * (length / parts)) + Math.Min(s, length % parts);

        private static int Size(int length, int parts, int s) => (length / parts) + (s < length % parts ? 1 : 0);

        private static int SliceOf(int at, int length, int parts)
        {
            int slice = length / parts, extra = length % parts, longer = extra * (slice + 1);
            return at < longer ? at / (slice + 1) : extra + ((at - longer) / slice);
        }

        private static int Wrap(int value, int count) => ((value % count) + count) % count;
    }
}
