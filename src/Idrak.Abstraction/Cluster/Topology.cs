// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;
using System.Text.Json;

namespace Idrak.Abstraction.Cluster;

/// <summary>One device of a node: the physical device it is (or is carved from), and its memory cap.</summary>
/// <param name="Device">The device on the machine that runs the rank ("cuda:0", "vulkan:0", "cpu").</param>
/// <param name="MemoryBytes">The hard cap on its memory, or null for the device's own.</param>
public sealed record ClusterDeviceSpec(string Device, long? MemoryBytes);

/// <summary>One machine of the cluster.</summary>
/// <param name="Name">Its name: the machine's host name, so a process finds its own node.</param>
/// <param name="Address">"host:port" where it can be reached, or null; the first node's is the coordinator rank 0 listens on.</param>
/// <param name="Devices">Its devices, one rank each, in rank order.</param>
public sealed record ClusterNodeSpec(string Name, string? Address, IReadOnlyList<ClusterDeviceSpec> Devices);

/// <summary>A pair of nodes joined by a link of their own.</summary>
/// <param name="A">One node's name.</param>
/// <param name="B">The other's.</param>
/// <param name="Link">The link profile's name (a rate suffix allowed).</param>
/// <param name="AddressA">
/// <paramref name="A"/>'s address on this link ("10.0.0.1", or "host:port" whose port is ignored), or null for its node's
/// address: a cable on a subnet of its own reaches each end at an address the LAN does not use (plan 23, phase C8).
/// </param>
/// <param name="AddressB"><paramref name="B"/>'s address on this link, or null for its node's.</param>
public sealed record ClusterLinkOverride(string A, string B, string Link, string? AddressA = null, string? AddressB = null);

/// <summary>What a simulated run of the topology draws from.</summary>
/// <param name="Seed">The seed of jitter and faults.</param>
/// <param name="Failures">The failure model's name.</param>
public sealed record ClusterSimulationSpec(int Seed, string Failures);

/// <summary>
/// A cluster: its nodes (machines), each with its devices (one rank each), and the links between them (plan 23). Ranks are
/// numbered from 0 in file order: the first node's devices, then the next node's. The world size is the device count,
/// never typed again.
/// </summary>
public interface IClusterTopology
{
    /// <summary>The nodes, in order.</summary>
    IReadOnlyList<ClusterNodeSpec> Nodes { get; }

    /// <summary>The number of ranks: every node's devices.</summary>
    int WorldSize { get; }

    /// <summary>The simulation's seed and failure model.</summary>
    ClusterSimulationSpec Simulation { get; }

    /// <summary>
    /// The link between two ranks: <c>same-device</c> when they share a device of one node, the node's intra-node link when
    /// they are different devices of one node, the pair's override or the inter-node link when they are on different nodes.
    /// </summary>
    ILinkProfile Link(int rankA, int rankB);

    /// <summary>The node <paramref name="rank"/> is on and its device's index in that node.</summary>
    (int Node, int Local) Place(int rank);

    /// <summary>The ranks node <paramref name="node"/> holds, in order.</summary>
    IReadOnlyList<int> Ranks(int node);

    /// <summary>The node named <paramref name="hostName"/> (ignoring case), or null.</summary>
    int? NodeOf(string hostName);

    /// <summary>
    /// Where <paramref name="from"/> reaches <paramref name="rank"/>: the address a link override joining their nodes gives
    /// <paramref name="rank"/>'s node on that link (a cable on a subnet of its own), else that node's address; null when the
    /// topology gives neither.
    /// </summary>
    string? AddressOf(int rank, int from) => Nodes[Place(rank).Node].Address;
}

/// <summary>
/// A topology with links of its own between pairs of nodes (a cable on a subnet of its own), besides its intra- and
/// inter-node links: the inspection lists which pairs they join.
/// </summary>
public interface IOverridingTopology : IClusterTopology
{
    /// <summary>The pairs of nodes with a link of their own.</summary>
    IReadOnlyList<ClusterLinkOverride> Overrides { get; }
}

/// <summary>
/// A topology that writes itself as a topology file's JSON (<see cref="ClusterTopology.Format"/>), which
/// <see cref="ClusterTopology.Parse(string)"/> reads back as the same topology.
/// </summary>
public interface ISavableTopology : IClusterTopology
{
    /// <summary>The topology as JSON, in the file's layout.</summary>
    string ToJson();
}

/// <summary>
/// The topology file (<c>idrak cluster init</c> writes it): JSON with comments and trailing commas allowed. Memory sizes
/// take B, KB/KiB, MB/MiB, GB/GiB, TB/TiB, all powers of 1,024 (decision 7), so "16GB" is a whole card's memory.
/// </summary>
public sealed class ClusterTopology : IOverridingTopology, ISavableTopology
{
    /// <summary>The format this version writes and reads.</summary>
    public const string Format = "idrak-topology/1";

    /// <summary>The link two ranks on one device of one node use.</summary>
    public const string SameDevice = "same-device";

    private readonly int[] _rankNode;
    private readonly int[] _rankLocal;
    private readonly int[][] _nodeRanks;
    private readonly string?[] _cableAddresses;                          // a node's address for a peer, at node · nodes + peer (null: its own)

    // The links as profiles, resolved through the providers handed over (Resolve): the intra-node link, two ranks on one
    // device's, and each pair of nodes' (its override, else the inter-node link, a shared adapter's share already taken) at
    // node a · nodes + node b. Null: the topology's links are names only.
    private readonly ILinkProfile? _intra, _same;
    private readonly ILinkProfile?[]? _between;

    private ClusterTopology(IReadOnlyList<ClusterNodeSpec> nodes, string? intraNode, string? interNode, IReadOnlyList<ClusterLinkOverride> overrides,
        ClusterSimulationSpec simulation, IClusterProviders? providers = null)
    {
        if (nodes.Count == 0)
        {
            throw new InvalidDataException("A topology needs at least one node.");
        }

        Nodes = nodes;
        _cableAddresses = new string?[nodes.Count * nodes.Count];
        IntraNode = intraNode;
        InterNode = interNode;
        Overrides = overrides;
        Simulation = simulation;

        int world = 0;
        bool mixesDevices = false;
        for (int n = 0; n < nodes.Count; n++)
        {
            var node = nodes[n];
            if (string.IsNullOrWhiteSpace(node.Name))
            {
                throw new InvalidDataException($"Node {n + 1} has no name.");
            }

            if (IndexOfName(nodes, node.Name, n) >= 0)
            {
                throw new InvalidDataException($"Two nodes are named '{node.Name}' (names are host names, compared ignoring case).");
            }

            if (node.Devices.Count == 0)
            {
                throw new InvalidDataException($"Node '{node.Name}' has no devices (\"gpus\"); each device is one rank.");
            }

            var seen = new List<string>();                              // the node's devices, each once, case ignored
            foreach (var device in node.Devices)
            {
                if (string.IsNullOrWhiteSpace(device.Device))
                {
                    throw new InvalidDataException($"Node '{node.Name}' has a device with no name (\"device\": \"cuda:0\", \"vulkan:0\" or \"cpu\").");
                }

                if (device.MemoryBytes is <= 0)
                {
                    throw new InvalidDataException($"Node '{node.Name}', device {device.Device}: the memory cap must be more than 0.");
                }

                if (!seen.Exists(d => d.Equals(device.Device, StringComparison.OrdinalIgnoreCase)))
                {
                    seen.Add(device.Device);
                }
            }

            mixesDevices |= seen.Count > 1;
            world = checked(world + node.Devices.Count);
        }

        // The links a topology needs are named (resolving a name to its profile is apart from these checks).
        if (mixesDevices && intraNode is null)
        {
            throw new InvalidDataException("A node has more than one device, so the topology needs \"links\": { \"intra-node\": … } (nvlink, pcie, shared-memory).");
        }

        if (nodes.Count > 1 && interNode is null)
        {
            throw new InvalidDataException("The topology has more than one node, so it needs \"links\": { \"inter-node\": … } (ethernet-1g, direct-link, infiniband, …).");
        }

        WorldSize = world;
        _rankNode = new int[world];
        _rankLocal = new int[world];
        _nodeRanks = new int[nodes.Count][];
        for (int n = 0, rank = 0; n < nodes.Count; n++)
        {
            _nodeRanks[n] = new int[nodes[n].Devices.Count];
            for (int local = 0; local < nodes[n].Devices.Count; local++, rank++)
            {
                _rankNode[rank] = n;
                _rankLocal[rank] = local;
                _nodeRanks[n][local] = rank;
            }
        }

        foreach (var o in overrides)
        {
            if (IndexOfName(nodes, o.A) is not (>= 0 and var a) || IndexOfName(nodes, o.B) is not (>= 0 and var b))
            {
                throw new InvalidDataException($"The link override between '{o.A}' and '{o.B}' names a node the topology does not have (nodes: {string.Join(", ", nodes.Select(x => x.Name))}).");
            }

            if (a == b)
            {
                throw new InvalidDataException($"The link override names node '{o.A}' twice; an override joins two different nodes.");
            }

            foreach (var (node, peer, address) in new[] { (a, b, o.AddressA), (b, a, o.AddressB) })
            {
                if (address is not null)
                {
                    _cableAddresses[node * nodes.Count + peer] = string.IsNullOrWhiteSpace(address)
                        ? throw new InvalidDataException($"The link override between '{o.A}' and '{o.B}' gives an empty address.")
                        : address.Trim();
                }
            }
        }

        if (string.IsNullOrWhiteSpace(simulation.Failures))
        {
            throw new InvalidDataException("The simulation's failure model has no name (\"none\" for none).");
        }

        if (providers is not null)
        {
            (_intra, _same, _between) = Profiles(providers);
        }
    }

    // The links' profiles through `providers`: the intra-node link, the same-device link (where a node repeats a device),
    // and each pair of nodes' link, its override's or the inter-node one, a link whose machines share one network adapter
    // among their ranks (a calibration found it, plan 23 C8) taken as each pair's share: the adapter's rate over the ranks of
    // the larger of the two nodes, never more than the pair's own link (a static share, so the virtual clock stays the same
    // bit for bit whatever order the rank threads charge it in).
    private (ILinkProfile? Intra, ILinkProfile? Same, ILinkProfile?[] Between) Profiles(IClusterProviders providers)
    {
        var intra = IntraNode is null ? null : ClusterProviders.LinkProfile(providers, IntraNode);
        var inter = InterNode is null ? null : ClusterProviders.LinkProfile(providers, InterNode);
        bool repeats = false;
        foreach (var node in Nodes)
        {
            for (int i = 0; i < node.Devices.Count && !repeats; i++)
            {
                for (int j = i + 1; j < node.Devices.Count; j++)
                {
                    repeats |= string.Equals(node.Devices[i].Device, node.Devices[j].Device, StringComparison.OrdinalIgnoreCase);
                }
            }
        }

        var same = repeats ? ClusterProviders.LinkProfile(providers, SameDevice) : null;
        int count = Nodes.Count;
        var between = new ILinkProfile?[count * count];
        foreach (var o in Overrides)
        {
            int a = IndexOfName(Nodes, o.A), b = IndexOfName(Nodes, o.B);
            if (between[a * count + b] is not null)
            {
                throw new InvalidDataException($"Two link overrides join '{o.A}' and '{o.B}'.");
            }

            between[a * count + b] = between[b * count + a] = ClusterProviders.LinkProfile(providers, o.Link);
        }

        for (int a = 0; a < count; a++)
        {
            for (int b = a + 1; b < count; b++)
            {
                var link = between[a * count + b] ?? inter;
                if (link is LinkProfile { AdapterBytesPerSecond: > 0 } shared)
                {
                    double each = shared.AdapterBytesPerSecond / Math.Max(_nodeRanks[a].Length, _nodeRanks[b].Length);
                    link = shared.BandwidthBytesPerSecond > 0 && shared.BandwidthBytesPerSecond <= each ? shared : shared.With(bandwidthBytesPerSecond: each);
                }

                between[a * count + b] = between[b * count + a] = link;
            }
        }

        return (intra, same, between);
    }

    /// <summary>Whether the links are resolved to profiles (<see cref="Resolve"/>), so <see cref="Link"/> answers.</summary>
    public bool Resolved => _between is not null;

    /// <summary>
    /// This topology with its links resolved to profiles through <paramref name="providers"/> (a run's
    /// <see cref="ClusterOptions.Providers"/>: each name, or a name with a rate suffix, among the link profiles handed
    /// over, a calibration applied).
    /// </summary>
    /// <exception cref="NotSupportedException">A link name is not handed over (not registered): the message names those handed over.</exception>
    /// <exception cref="InvalidDataException">Two overrides join the same nodes.</exception>
    public ClusterTopology Resolve(IClusterProviders providers)
    {
        ArgumentNullException.ThrowIfNull(providers);
        return new(Nodes, IntraNode, InterNode, Overrides, Simulation, providers);
    }

    /// <inheritdoc />
    public IReadOnlyList<ClusterNodeSpec> Nodes { get; }

    /// <inheritdoc />
    public int WorldSize { get; }

    /// <inheritdoc />
    public ClusterSimulationSpec Simulation { get; }

    /// <summary>The intra-node link's name as given, or null.</summary>
    public string? IntraNode { get; }

    /// <summary>The inter-node link's name as given, or null.</summary>
    public string? InterNode { get; }

    /// <summary>The pairs of nodes with a link of their own.</summary>
    public IReadOnlyList<ClusterLinkOverride> Overrides { get; }

    /// <summary>The first node's address, where rank 0 listens, or null when the file gives none.</summary>
    public string? Coordinator => Nodes[0].Address;

    /// <summary>A topology from its parts (its links named: <see cref="Resolve"/> makes them profiles).</summary>
    /// <exception cref="InvalidDataException">A part is missing or inconsistent; the message names it.</exception>
    public static ClusterTopology Create(IReadOnlyList<ClusterNodeSpec> nodes, string? intraNode, string? interNode,
        IReadOnlyList<ClusterLinkOverride>? overrides = null, ClusterSimulationSpec? simulation = null)
    {
        ArgumentNullException.ThrowIfNull(nodes);
        return new(nodes, intraNode, interNode, overrides ?? [], simulation ?? new ClusterSimulationSpec(1, "none"));
    }

    /// <inheritdoc />
    public ILinkProfile Link(int rankA, int rankB)
    {
        CheckRank(rankA);
        CheckRank(rankB);
        if (rankA == rankB)
        {
            throw new ArgumentException($"Rank {rankA} has no link to itself.");
        }

        var between = _between ?? throw new InvalidOperationException(
            $"The topology's links are names (between ranks {rankA} and {rankB}); resolve them to profiles with the providers handed over (ClusterTopology.Resolve, ClusterOptions.Providers).");
        int a = _rankNode[rankA], b = _rankNode[rankB];
        if (a == b)
        {
            var devices = Nodes[a].Devices;
            return (string.Equals(devices[_rankLocal[rankA]].Device, devices[_rankLocal[rankB]].Device, StringComparison.OrdinalIgnoreCase) ? _same : _intra)
                ?? throw new InvalidOperationException($"Ranks {rankA} and {rankB} share node '{Nodes[a].Name}' and the topology names no link between them.");
        }

        return between[a * Nodes.Count + b] ?? throw new InvalidOperationException($"The topology names no link between nodes '{Nodes[a].Name}' and '{Nodes[b].Name}'.");
    }

    /// <inheritdoc />
    public string? AddressOf(int rank, int from)
    {
        CheckRank(rank);
        CheckRank(from);
        int node = _rankNode[rank], peer = _rankNode[from];
        return node != peer && _cableAddresses[node * Nodes.Count + peer] is { } cable ? cable : Nodes[node].Address;
    }

    /// <inheritdoc />
    public (int Node, int Local) Place(int rank)
    {
        CheckRank(rank);
        return (_rankNode[rank], _rankLocal[rank]);
    }

    /// <inheritdoc />
    public IReadOnlyList<int> Ranks(int node)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(node);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(node, Nodes.Count);
        return _nodeRanks[node];
    }

    /// <inheritdoc />
    public int? NodeOf(string hostName)
    {
        ArgumentNullException.ThrowIfNull(hostName);
        return IndexOfName(Nodes, hostName) is >= 0 and var n ? n : null;
    }

    // The place of the node named `name` (case ignored) among the first `count` of `nodes` (all by default), or -1.
    private static int IndexOfName(IReadOnlyList<ClusterNodeSpec> nodes, string name, int count = int.MaxValue)
    {
        for (int i = 0; i < nodes.Count && i < count; i++)
        {
            if (string.Equals(nodes[i].Name, name, StringComparison.OrdinalIgnoreCase))
            {
                return i;
            }
        }

        return -1;
    }

    private void CheckRank(int rank)
    {
        if ((uint)rank >= (uint)WorldSize)
        {
            throw new ArgumentOutOfRangeException(nameof(rank), rank, $"The topology has ranks 0 to {WorldSize - 1}.");
        }
    }

    /// <summary>Reads the topology file at <paramref name="path"/>.</summary>
    /// <exception cref="InvalidDataException">The file is not a topology; the message names the file and the key.</exception>
    public static ClusterTopology Load(string path)
    {
        try
        {
            return Parse(File.ReadAllBytes(path));
        }
        catch (InvalidDataException e)
        {
            throw new InvalidDataException($"{path}: {e.Message}", e);
        }
    }

    /// <summary>Reads a topology from JSON text.</summary>
    /// <exception cref="InvalidDataException">It is not a topology; the message names the key.</exception>
    public static ClusterTopology Parse(string json) => Parse(Encoding.UTF8.GetBytes(json));

    /// <summary>Reads a topology from UTF-8 JSON.</summary>
    /// <exception cref="InvalidDataException">It is not a topology; the message names the key.</exception>
    public static ClusterTopology Parse(ReadOnlySpan<byte> utf8Json)
    {
        JsonDocument document;
        try
        {
            var reader = new Utf8JsonReader(utf8Json, new JsonReaderOptions { CommentHandling = JsonCommentHandling.Skip, AllowTrailingCommas = true });
            document = JsonDocument.ParseValue(ref reader);
        }
        catch (JsonException e)
        {
            throw new InvalidDataException($"not JSON: {e.Message}", e);
        }

        using (document)
        {
            var root = document.RootElement;
            Expect(root, JsonValueKind.Object, "the file");
            Keys(root, "the file", "format", "nodes", "links", "simulation");
            if (root.TryGetProperty("format", out var format))
            {
                CheckFormat(Text(format, "format"));
            }

            if (!root.TryGetProperty("nodes", out var nodesElement))
            {
                throw new InvalidDataException("no \"nodes\": a topology lists its machines, each with its devices.");
            }

            Expect(nodesElement, JsonValueKind.Array, "\"nodes\"");
            var nodes = new List<ClusterNodeSpec>();
            foreach (var node in nodesElement.EnumerateArray())
            {
                string where = $"node {nodes.Count + 1}";
                Expect(node, JsonValueKind.Object, where);
                Keys(node, where, "name", "address", "gpus");
                string name = node.TryGetProperty("name", out var n) ? Text(n, where + " \"name\"") : throw new InvalidDataException($"{where} has no \"name\".");
                string? address = node.TryGetProperty("address", out var addr) ? Text(addr, $"node '{name}' \"address\"") : null;
                if (!node.TryGetProperty("gpus", out var gpus))
                {
                    throw new InvalidDataException($"node '{name}' has no \"gpus\": each entry is one rank's device.");
                }

                Expect(gpus, JsonValueKind.Array, $"node '{name}' \"gpus\"");
                var devices = new List<ClusterDeviceSpec>();
                foreach (var gpu in gpus.EnumerateArray())
                {
                    string at = $"node '{name}' device {devices.Count + 1}";
                    Expect(gpu, JsonValueKind.Object, at);
                    Keys(gpu, at, "device", "memory");
                    string device = gpu.TryGetProperty("device", out var d) ? Text(d, at + " \"device\"") : throw new InvalidDataException($"{at} has no \"device\".");
                    long? memory = null;
                    if (gpu.TryGetProperty("memory", out var m))
                    {
                        try
                        {
                            memory = ParseMemory(Text(m, at + " \"memory\""));
                        }
                        catch (FormatException e)
                        {
                            throw new InvalidDataException($"{at}: {e.Message}", e);
                        }
                    }

                    devices.Add(new ClusterDeviceSpec(device, memory));
                }

                nodes.Add(new ClusterNodeSpec(name, address, devices));
            }

            string? intra = null, inter = null;
            var overrides = new List<ClusterLinkOverride>();
            if (root.TryGetProperty("links", out var links))
            {
                Expect(links, JsonValueKind.Object, "\"links\"");
                Keys(links, "\"links\"", "intra-node", "inter-node", "overrides");
                intra = links.TryGetProperty("intra-node", out var i) ? Text(i, "\"intra-node\"") : null;
                inter = links.TryGetProperty("inter-node", out var o) ? Text(o, "\"inter-node\"") : null;
                if (links.TryGetProperty("overrides", out var list))
                {
                    Expect(list, JsonValueKind.Array, "\"overrides\"");
                    foreach (var entry in list.EnumerateArray())
                    {
                        string at = $"override {overrides.Count + 1}";
                        Expect(entry, JsonValueKind.Object, at);
                        Keys(entry, at, "between", "type", "address");
                        if (!entry.TryGetProperty("between", out var between) || between.ValueKind != JsonValueKind.Array || between.GetArrayLength() != 2)
                        {
                            throw new InvalidDataException($"{at} needs \"between\": [two node names].");
                        }

                        string type = entry.TryGetProperty("type", out var t) ? Text(t, at + " \"type\"") : throw new InvalidDataException($"{at} has no \"type\" (a link profile).");
                        string? first = null, second = null;
                        if (entry.TryGetProperty("address", out var cable))
                        {
                            // Each end's address on the link, in the order of "between" (null: that node's own address).
                            if (cable.ValueKind != JsonValueKind.Array || cable.GetArrayLength() != 2)
                            {
                                throw new InvalidDataException($"{at} \"address\" is [the first node's address on the link, the second's] (null for a node's own).");
                            }

                            first = cable[0].ValueKind == JsonValueKind.Null ? null : Text(cable[0], at + " \"address\"");
                            second = cable[1].ValueKind == JsonValueKind.Null ? null : Text(cable[1], at + " \"address\"");
                        }

                        overrides.Add(new ClusterLinkOverride(Text(between[0], at + " \"between\""), Text(between[1], at + " \"between\""), type, first, second));
                    }
                }
            }

            var simulation = new ClusterSimulationSpec(1, "none");
            if (root.TryGetProperty("simulation", out var sim))
            {
                Expect(sim, JsonValueKind.Object, "\"simulation\"");
                Keys(sim, "\"simulation\"", "seed", "failures");
                int seed = 1;
                if (sim.TryGetProperty("seed", out var s) && (s.ValueKind != JsonValueKind.Number || !s.TryGetInt32(out seed)))
                {
                    throw new InvalidDataException("\"seed\" is not a whole number.");
                }

                simulation = new ClusterSimulationSpec(seed, sim.TryGetProperty("failures", out var f) ? Text(f, "\"failures\"") : "none");
            }

            return new ClusterTopology(nodes, intra, inter, overrides, simulation);
        }
    }

    /// <summary>The topology as JSON, in the file's layout (no comments; <c>idrak cluster init</c> adds them).</summary>
    public string ToJson()
    {
        var buffer = new System.Buffers.ArrayBufferWriter<byte>();
        using (var w = new Utf8JsonWriter(buffer, new JsonWriterOptions { Indented = true }))
        {
            w.WriteStartObject();
            w.WriteString("format", Format);
            w.WriteStartArray("nodes");
            foreach (var node in Nodes)
            {
                w.WriteStartObject();
                w.WriteString("name", node.Name);
                if (node.Address is { } address)
                {
                    w.WriteString("address", address);
                }

                w.WriteStartArray("gpus");
                foreach (var device in node.Devices)
                {
                    w.WriteStartObject();
                    w.WriteString("device", device.Device);
                    if (device.MemoryBytes is { } bytes)
                    {
                        w.WriteString("memory", FormatMemory(bytes));
                    }

                    w.WriteEndObject();
                }

                w.WriteEndArray();
                w.WriteEndObject();
            }

            w.WriteEndArray();
            w.WriteStartObject("links");
            if (IntraNode is { } intra)
            {
                w.WriteString("intra-node", intra);
            }

            if (InterNode is { } inter)
            {
                w.WriteString("inter-node", inter);
            }

            w.WriteStartArray("overrides");
            foreach (var o in Overrides)
            {
                w.WriteStartObject();
                w.WriteStartArray("between");
                w.WriteStringValue(o.A);
                w.WriteStringValue(o.B);
                w.WriteEndArray();
                w.WriteString("type", o.Link);
                if (o.AddressA is not null || o.AddressB is not null)
                {
                    w.WriteStartArray("address");
                    foreach (string? address in (string?[])[o.AddressA, o.AddressB])
                    {
                        if (address is null)
                        {
                            w.WriteNullValue();
                        }
                        else
                        {
                            w.WriteStringValue(address);
                        }
                    }

                    w.WriteEndArray();
                }

                w.WriteEndObject();
            }

            w.WriteEndArray();
            w.WriteEndObject();
            w.WriteStartObject("simulation");
            w.WriteNumber("seed", Simulation.Seed);
            w.WriteString("failures", Simulation.Failures);
            w.WriteEndObject();
            w.WriteEndObject();
        }

        return Encoding.UTF8.GetString(buffer.WrittenSpan) + "\n";
    }

    /// <summary>
    /// Reads a memory size: a number (decimals allowed) and a unit of B, KB/KiB, MB/MiB, GB/GiB or TB/TiB, all powers of
    /// 1,024 (decision 7); a bare number is bytes. Case is ignored.
    /// </summary>
    /// <exception cref="FormatException">It is not a size; the message says what is accepted.</exception>
    public static long ParseMemory(ReadOnlySpan<char> text)
    {
        var trimmed = text.Trim();
        int split = trimmed.Length;
        while (split > 0 && char.IsAsciiLetter(trimmed[split - 1]))
        {
            split--;
        }

        var unit = trimmed[split..];
        var number = trimmed[..split].TrimEnd();
        int power = unit.Length == 0 ? 0 : char.ToUpperInvariant(unit[0]) switch
        {
            'B' when unit.Length == 1 => 0,
            'K' => 1,
            'M' => 2,
            'G' => 3,
            'T' => 4,
            _ => -1,
        };
        bool unitOk = unit.Length switch
        {
            0 => true,
            1 => power >= 0,
            2 => power > 0 && char.ToUpperInvariant(unit[1]) == 'B',
            3 => power > 0 && char.ToUpperInvariant(unit[1]) == 'I' && char.ToUpperInvariant(unit[2]) == 'B',
            _ => false,
        };
        if (!unitOk || power < 0 || !double.TryParse(number, NumberStyles.AllowDecimalPoint, CultureInfo.InvariantCulture, out double count) || !(count >= 0))
        {
            throw new FormatException($"'{text.ToString()}' is not a memory size (a number and B, KB, MB, GB or TB; KiB, MiB, GiB and TiB mean the same, powers of 1,024).");
        }

        double bytes = Math.Round(count * PortableMath.Pow(1024, power));
        return bytes < long.MaxValue ? (long)bytes : throw new FormatException($"'{text.ToString()}' is too large a memory size.");
    }

    /// <summary>A memory size as the file writes it: the largest unit that divides it exactly ("8GB", "512MB", "100B").</summary>
    public static string FormatMemory(long bytes)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(bytes);
        ReadOnlySpan<string> units = ["B", "KB", "MB", "GB", "TB"];
        int power = 0;
        long value = bytes;
        while (power < units.Length - 1 && value != 0 && value % 1024 == 0)
        {
            value /= 1024;
            power++;
        }

        return value.ToString(CultureInfo.InvariantCulture) + units[power];
    }

    private static void CheckFormat(string format)
    {
        const string prefix = "idrak-topology/";
        if (!format.StartsWith(prefix, StringComparison.Ordinal) || !int.TryParse(format.AsSpan(prefix.Length), NumberStyles.None, CultureInfo.InvariantCulture, out int version))
        {
            throw new InvalidDataException($"\"format\" is '{format}', not '{Format}'.");
        }

        if (version > 1)
        {
            throw new InvalidDataException($"\"format\" is '{format}', written by a newer Idrak; this one reads '{Format}'.");
        }
    }

    private static void Expect(JsonElement element, JsonValueKind kind, string where)
    {
        if (element.ValueKind != kind)
        {
            throw new InvalidDataException($"{where} is {element.ValueKind.ToString().ToLowerInvariant()}, not {(kind == JsonValueKind.Array ? "a list" : "an object")}.");
        }
    }

    private static string Text(JsonElement element, string where) =>
        element.ValueKind == JsonValueKind.String && element.GetString() is { Length: > 0 } text
            ? text
            : throw new InvalidDataException($"{where} is not a text value.");

    private static void Keys(JsonElement element, string where, params ReadOnlySpan<string> allowed)
    {
        foreach (var property in element.EnumerateObject())
        {
            bool known = false;
            foreach (string key in allowed)
            {
                known |= property.NameEquals(key);
            }

            if (!known)
            {
                throw new InvalidDataException($"{where} has an unknown key \"{property.Name}\" (allowed: {string.Join(", ", allowed.ToArray())}).");
            }
        }
    }
}
