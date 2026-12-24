// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;

namespace Idrak.Abstraction.Cluster;

/// <summary>Which state a sharded run splits across the ranks (ZeRO-style, plan 23 phase C6).</summary>
public enum ShardMode
{
    /// <summary>Every rank holds everything.</summary>
    None,

    /// <summary>Each rank holds its share of the optimizer's state.</summary>
    Optimizer,

    /// <summary>Its share of the optimizer's state and of the gradients.</summary>
    Gradients,

    /// <summary>Its share of the optimizer's state, the gradients and the weights.</summary>
    Parameters,
}

/// <summary>Where a simulated cluster's ranks run.</summary>
public enum SimulationMode
{
    /// <summary>Every rank a thread of this process, joined by the "sim" transport: fast and deterministic.</summary>
    InProcess,

    /// <summary>One process per rank over localhost, through the real transports, optionally throttled to the links.</summary>
    Localhost,
}

/// <summary>Which clock a run's throughput figures use.</summary>
public enum ThroughputClock
{
    /// <summary>The time the run took here.</summary>
    Wall,

    /// <summary>The virtual clock's time: the cluster the topology describes.</summary>
    Simulated,
}

/// <summary>
/// The shared secret ranks prove to each other in their first message (an HMAC, <see cref="WireFormat.SignHello"/>). It is
/// read from <c>IDRAK_CLUSTER_KEY</c>, never from a command line, and never written: <see cref="ToString"/> hides it.
/// </summary>
public sealed class ClusterKey
{
    /// <summary>The fewest characters a key may have.</summary>
    public const int MinimumLength = 16;

    private readonly byte[] _bytes;

    private ClusterKey(byte[] bytes) => _bytes = bytes;

    internal ReadOnlySpan<byte> Bytes => _bytes;

    /// <summary>A key from its text (UTF-8).</summary>
    /// <exception cref="ArgumentException">Shorter than <see cref="MinimumLength"/> characters.</exception>
    public static ClusterKey FromText(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        if (text.Length < MinimumLength)
        {
            throw new ArgumentException($"A cluster key needs at least {MinimumLength} characters.", nameof(text));
        }

        return new ClusterKey(Encoding.UTF8.GetBytes(text));
    }

    /// <summary>"(secret)": the key is never written.</summary>
    public override string ToString() => "(secret)";
}

/// <summary>
/// The settings of a simulated run (plan 23). The seed and the failure model come from the topology file's "simulation"
/// block unless set here.
/// </summary>
public sealed record SimulationOptions
{
    /// <summary>The seed of jitter and faults, or null for the topology's (<c>IDRAK_CLUSTER_SEED</c>).</summary>
    public int? Seed { get; init; }

    /// <summary>Where the ranks run (<c>IDRAK_CLUSTER_MODE</c>: in-process or localhost).</summary>
    public SimulationMode Mode { get; init; } = SimulationMode.InProcess;

    /// <summary>Whether localhost transfers are paced to the topology's links (<c>IDRAK_CLUSTER_THROTTLE</c>: 1 or 0).</summary>
    public bool Throttle { get; init; } = true;

    /// <summary>The failure model, or null for the topology's (<c>IDRAK_CLUSTER_FAILURES</c>).</summary>
    public string? Failures { get; init; }

    /// <summary>
    /// The last step a replay runs (steps 0 to this one, then every rank sits the rest out), or null for a whole run
    /// (<c>IDRAK_CLUSTER_REPLAY_STEP</c>).
    /// </summary>
    public long? ReplayStep { get; init; }

    /// <summary>The clock throughput figures use (<c>IDRAK_CLUSTER_CLOCK</c>: wall or simulated).</summary>
    public ThroughputClock Clock { get; init; } = ThroughputClock.Wall;

    /// <summary>
    /// The device on this machine every fake device is carved from ("cuda:0", "cpu"), whatever its topology entry names,
    /// or null for the entry's own (<c>IDRAK_CLUSTER_CARVE_FROM</c>). It runs a topology written for other machines (a
    /// rental's cuda:0 to cuda:7) on this one: links keep the file's names, devices come from here.
    /// </summary>
    public string? CarveFrom { get; init; }

    /// <summary>The file the run's event log is written to, or null to keep it in memory only (<c>IDRAK_CLUSTER_EVENT_LOG</c>).</summary>
    public string? EventLog { get; init; }

    /// <summary>Whether the event log records every transfer beside the steps' clocks and the faults (<c>IDRAK_CLUSTER_LOG_TRANSFERS</c>: 1 or 0).</summary>
    public bool LogTransfers { get; init; } = true;

    /// <summary>
    /// How often the event log's file (<see cref="EventLog"/>) takes what the ranks recorded while the run goes: every this
    /// many steps a rank begins, its records since the last time are appended, so the file is readable mid-run and memory
    /// holds only what was not written yet; 0 writes it at the end only (<c>IDRAK_CLUSTER_EVENT_LOG_FLUSH</c>, steps).
    /// The finished file is the same bytes either way.
    /// </summary>
    public int EventLogFlushSteps { get; init; } = 1;

    /// <summary>
    /// The control file a launcher steers this run's processes through (<see cref="ClusterControlFile"/>: pause, resume and
    /// stop at a step boundary; plan 23, phase C9), or null for none (<c>IDRAK_CLUSTER_CONTROL</c>; the dashboard sets it for a
    /// localhost run it starts). Read by rank 0 of a group of processes as it begins each step.
    /// </summary>
    public string? Control { get; init; }

    /// <summary>How often rank 0 reads the control file again while the run is paused (<c>IDRAK_CLUSTER_CONTROL_POLL</c>, seconds).</summary>
    public TimeSpan ControlPoll { get; init; } = TimeSpan.FromMilliseconds(200);

    /// <summary>
    /// Whether an in-process run gives its carved devices back when it ends, and a rank's when the rank fails (their
    /// separate backends disposed: memory, kernels and streams, so runs one after another do not grow the device's memory;
    /// tensors left on them can no longer be used), or keeps them for the next run that carves alike, pools included
    /// (<c>IDRAK_CLUSTER_RELEASE_DEVICES</c>: 1 or 0).
    /// </summary>
    public bool ReleaseDevices { get; init; } = true;
}

/// <summary>
/// Everything a cluster run can be told (plan 23): where the topology is and which rank this process is, how ranks reach
/// each other, and the policies of the collectives and of training. Each field has an environment variable
/// (<see cref="FromEnvironment"/>); defaults are measured at run time where a size matters, and nothing names a card, a
/// link speed or a memory size. With a topology file the rank, world size and coordinator come from the file, and the
/// variables only check it.
/// </summary>
public sealed record ClusterOptions
{
    /// <summary>The topology file (<c>IDRAK_CLUSTER_TOPOLOGY</c>), or null for one node with the devices given.</summary>
    public string? Topology { get; init; }

    /// <summary>Which node of the file this machine is (<c>IDRAK_CLUSTER_NODE</c>), or null for the node named after this host.</summary>
    public string? Node { get; init; }

    /// <summary>This process's rank (<c>IDRAK_RANK</c>), or null: from the file when this node holds one rank.</summary>
    public int? Rank { get; init; }

    /// <summary>The number of ranks (<c>IDRAK_WORLD_SIZE</c>), or null: the file's device count.</summary>
    public int? WorldSize { get; init; }

    /// <summary>Where rank 0 listens (<c>IDRAK_COORDINATOR</c>, "host:port"), or null: the file's first node's address.</summary>
    public string? Coordinator { get; init; }

    /// <summary>
    /// The device kinds a rank's device name ("cuda:0") is found in, walked in order, each kind's own name compared
    /// (Idrak.Gpu's <c>BuiltInDevices.All</c>); null: the CPU's kind alone.
    /// </summary>
    public Devices.IDeviceKinds? DeviceKinds { get; init; }

    /// <summary>
    /// What the run is built from (<see cref="IClusterProviders"/>: transports, selectors, collectives, gradient
    /// synchronisations, stop agreements, pipeline schedules, failure models, link profiles, steerings), handed over by
    /// whoever starts it; the names below pick among them. None by default: a run names what it lacks as not registered.
    /// Not read from the environment: each process's edge (the command line, an app) hands its own over.
    /// </summary>
    public IClusterProviders Providers { get; init; } = ClusterProviders.None;

    /// <summary>The transport by name, or "auto" for the selector's choice per pair
    /// (<c>IDRAK_CLUSTER_TRANSPORT</c>).</summary>
    public string Transport { get; init; } = "auto";

    /// <summary>The transport selector that picks each pair's transport when <see cref="Transport"/> is "auto", by name
    /// among <see cref="Providers"/>' (<c>IDRAK_CLUSTER_SELECTOR</c>).</summary>
    public string Selector { get; init; } = "fastest";

    /// <summary>The collective algorithm's name, or null: "hierarchical" when the topology has more than one node, else
    /// "ring" (<c>IDRAK_CLUSTER_COLLECTIVE</c>).</summary>
    public string? Collective { get; init; }

    /// <summary>The shared secret of the handshake (<c>IDRAK_CLUSTER_KEY</c>), or null: nothing listens beyond this machine without one.</summary>
    public ClusterKey? Key { get; init; }

    /// <summary>The port this rank listens on for its peers; 0 lets the system pick and tells the coordinator (<c>IDRAK_CLUSTER_PORT</c>).</summary>
    public int ListenPort { get; init; }

    /// <summary>How long any wait for a peer lasts (<c>IDRAK_CLUSTER_TIMEOUT</c>, seconds).</summary>
    public TimeSpan Timeout { get; init; } = TimeSpan.FromSeconds(120);

    /// <summary>Connection attempts at the rendezvous (<c>IDRAK_CLUSTER_RETRIES</c>).</summary>
    public int Retries { get; init; } = 3;

    /// <summary>
    /// How the ranks agree on a stop one of them asks for (Plan 27, R7: Ctrl+C, a timeout, a stop request): the name of one
    /// handed over (<see cref="Providers"/>: Idrak.Network's "all-reduce", Idrak.Cluster's "shared", or an app's), or "auto":
    /// "shared" for an in-process simulated cluster's ranks where it is handed over, else "all-reduce" (<c>IDRAK_CLUSTER_STOP</c>).
    /// </summary>
    public string StopAgreement { get; init; } = StopAgreements.Automatic;

    /// <summary>
    /// The step boundaries between the stop agreement's own one-value all-reduces when no collective of the step carried the
    /// flag (the gradient reduction carries it every step): 1 checks at every boundary, N every N-th, so a stop may wait up to
    /// N boundaries (<c>IDRAK_CLUSTER_STOP_EVERY</c>).
    /// </summary>
    public int StopEvery { get; init; } = 1;

    /// <summary>
    /// How long a rank that asked for a stop waits for the ranks to agree on it before it gives up and leaves its step on its
    /// own, saying why (the others then wait until <see cref="Timeout"/>); zero waits as long as the step takes
    /// (<c>IDRAK_CLUSTER_STOP_WAIT</c>, seconds).
    /// </summary>
    public TimeSpan StopWait { get; init; } = TimeSpan.Zero;

    /// <summary>
    /// The bytes of a chunk in flight, or null: measured at the first collective over a real transport (once per transport,
    /// kept in the tuning cache, <see cref="ClusterCache"/>; on the simulator's virtual clock one message a piece, so a
    /// prediction and a replay stay exact) (<c>IDRAK_CLUSTER_CHUNK_BYTES</c>).
    /// </summary>
    public long? ChunkBytes { get; init; }

    /// <summary>
    /// The all-reduce the chunk size is measured with when <see cref="ChunkBytes"/> is unset: each candidate chunk (powers of
    /// 4 from 64 KiB up to it) times it, and the fastest on the slowest rank is kept (<c>IDRAK_CLUSTER_CHUNK_PROBE</c>, bytes).
    /// </summary>
    public long ChunkProbeBytes { get; init; } = 4L << 20;

    /// <summary>The file the measured chunk and bucket sizes are kept in, or null for the tuning cache's (<c>IDRAK_CLUSTER_TUNING_FILE</c>; empty: none kept).</summary>
    public string? TuningFile { get; init; }

    /// <summary>
    /// Chunks in flight each way: a sender has at most this many messages to one peer under one tag that the peer has not
    /// taken yet (the simulator's pipes, and since phase C6 the real transports' receive queues), so a fast sender cannot
    /// fill a slow receiver's memory (<c>IDRAK_CLUSTER_IN_FLIGHT</c>).
    /// </summary>
    public int InFlight { get; init; } = 2;

    /// <summary>
    /// The most bytes a rank holds received from one peer under one tag and not yet taken; the sender waits beyond it. A
    /// message larger still travels alone (one is always let go when none is outstanding), so ranks that all send before
    /// they receive never wait on each other. Null: <see cref="InFlight"/> messages alone bound it (<c>IDRAK_CLUSTER_RECEIVE_BYTES</c>).
    /// </summary>
    public long? ReceiveBytes { get; init; }

    /// <summary>
    /// Whether a gradient bucket finished during the backward pass is copied to the host in the background (the device's
    /// pinned staging slots, queued behind the backward pass's work) and waited for by the thread that reduces it, so the
    /// training thread never waits for the device; 0 copies it on the training thread. The values are the same either way
    /// (<c>IDRAK_CLUSTER_ASYNC_STAGING</c>: 1 or 0).
    /// </summary>
    public bool AsyncStaging { get; init; } = true;

    /// <summary>
    /// Whether collectives over a transport that moves device memory itself ("pcie-host", "nvlink" in one process) keep each
    /// chunk on the device and sum it there with the device's kernels, instead of staging it through host memory; the sums
    /// are the same bit for bit. Elsewhere chunks are staged through the host, and the telemetry says which
    /// (<c>IDRAK_CLUSTER_DEVICE_COLLECTIVES</c>: 1 or 0).
    /// </summary>
    public bool DeviceCollectives { get; init; } = true;

    /// <summary>
    /// Whether a pipeline's activations and their gradients cross between stages device to device over a transport that
    /// hands device memory over (<see cref="IDeviceTransport"/>: "pcie-host", "nvlink" in one process), instead of through
    /// host memory; the values are the same bit for bit, and the pipeline's telemetry says which (plan 23, C8b;
    /// <c>IDRAK_CLUSTER_DEVICE_ACTIVATIONS</c>: 1 or 0).
    /// </summary>
    public bool DeviceActivations { get; init; } = true;

    /// <summary>
    /// Whether a real transport's receive that waits is woken directly by the thread that queues its message, instead of
    /// through the thread pool (a channel's continuation); the messages are the same (plan 23, C8b; <c>IDRAK_CLUSTER_DIRECT_WAKE</c>: 1 or 0).
    /// </summary>
    public bool DirectWake { get; init; } = true;

    /// <summary>
    /// Whether a rank that holds part of a model (a pipeline stage, a parameters shard) reads only its own tensors from the
    /// checkpoint: the model is loaded deferred (no weight read until a rank moves its part to its device), so no rank builds
    /// or holds the whole model on the host or the device; 0 loads the whole model on every rank first, as before C8b (plan
    /// 23, C8b; <c>IDRAK_CLUSTER_OWN_TENSORS</c>: 1 or 0).
    /// </summary>
    public bool OwnTensorsOnly { get; init; } = true;

    /// <summary>
    /// Whether a checkpoint of a pipeline or a sharded run is streamed to rank 0 one tensor at a time (each rank sends its
    /// own tensors and optimizer entries as rank 0 writes them, in the one-process format), instead of every rank's share
    /// gathered whole first; the files are the same byte for byte (plan 23, C8b; <c>IDRAK_CLUSTER_STREAMED_SAVE</c>: 1 or 0).
    /// </summary>
    public bool StreamedSave { get; init; } = true;

    /// <summary>
    /// With <see cref="Shard"/> = parameters: the most bytes of weights one layer gathered whole holds; a module whose
    /// parameters fit is gathered just before its forward (and its backward) and freed after, a larger one is entered
    /// through its children. Null: each rank's share of the trained parameters (their bytes over the world size), so a
    /// gathered layer costs at most one share (<c>IDRAK_CLUSTER_GATHER_BYTES</c>).
    /// </summary>
    public long? GatherBytes { get; init; }

    /// <summary>
    /// Whether every rank runs rank 0's measured kernel choices (a kernel's variant, its splits, the workgroup width,
    /// the attention path) instead of measuring its own, so a seeded run
    /// on N ranks runs the kernels one process runs. Rank 0 still measures (or reads its cache); a rank on another
    /// device or driver than rank 0's keeps its own and says so (<see cref="Diagnostics.MeasuredChoicesShared"/>).
    /// Speed is unchanged; 0 lets each rank measure its own (<c>IDRAK_CLUSTER_SHARE_TUNING</c>: 1 or 0).
    /// </summary>
    public bool ShareTuning { get; init; } = true;

    /// <summary>The socket buffers' bytes, or null for the system's (<c>IDRAK_CLUSTER_SOCKET_BUFFER</c>).</summary>
    public long? SocketBufferBytes { get; init; }

    /// <summary>
    /// The bytes of a gradient bucket: the gradients are reduced a bucket at a time, each bucket sent as soon as the
    /// backward pass finished its parameters (<see cref="Overlap"/>); null: measured once at run time, on the first step
    /// (the backward pass's time, the link's latency and rate against the gradients' size, the same on every rank), never
    /// a fixed size (<c>IDRAK_CLUSTER_BUCKET_BYTES</c>).
    /// </summary>
    public long? BucketBytes { get; init; }

    /// <summary>
    /// Whether gradient buckets are reduced while the backward pass continues (each bucket sent once the backward pass
    /// finished its parameters) rather than all after it; the result is the same bit for bit (<c>IDRAK_CLUSTER_OVERLAP</c>: 1 or 0).
    /// </summary>
    public bool Overlap { get; init; } = true;

    /// <summary>
    /// How a gradient bucket is compressed on its way: the name of one of Idrak.Network's compressions ("none",
    /// "top-k"), or null: "top-k" when <see cref="TopK"/> is set, else "none" (<c>IDRAK_CLUSTER_COMPRESSION</c>).
    /// </summary>
    public string? Compression { get; init; }

    /// <summary>
    /// The cost of one collective's messages beyond their bytes (the wire header, the transport's own per-message work) that
    /// the measured bucket size counts, or null: measured on this machine (on a real transport it is in the timed latency
    /// already; on the simulator, whose built-in links carry no latency, it is the wall time of a tiny collective here,
    /// measured once per process so a seed's run replays alike) (<c>IDRAK_CLUSTER_MESSAGE_COST</c>, seconds).
    /// </summary>
    public TimeSpan? MessageCost { get; init; }

    /// <summary>The compression a run uses: <see cref="Compression"/>, or the one <see cref="TopK"/> implies.</summary>
    public string CompressionName => Compression ?? (TopK > 0 ? "top-k" : "none");

    /// <summary>The share of gradient values sent (largest first), from 0 to 1; 0 sends them all (<c>IDRAK_CLUSTER_TOPK</c>).</summary>
    public double TopK { get; init; }

    /// <summary>
    /// Whether what a compression did not send (the values top-k leaves out) is added
    /// to the next step's values (<c>IDRAK_CLUSTER_ERROR_FEEDBACK</c>: 1 or 0).
    /// </summary>
    public bool ErrorFeedback { get; init; } = true;

    /// <summary>
    /// Local SGD: each rank steps on its own gradients and the weights (not the gradients) are averaged across the ranks
    /// every this many steps, weighted by each rank's rows; 0 sums the gradients every step (<c>IDRAK_CLUSTER_LOCAL_SGD</c>).
    /// Setting it picks the "local-sgd" synchronisation unless <see cref="GradientSync"/> names another.
    /// </summary>
    public int LocalSgdEvery { get; init; }

    /// <summary>Rank 0 sends its weights every this many steps (ranks of different device kinds round apart); 0 never (<c>IDRAK_CLUSTER_SYNC_WEIGHTS</c>).</summary>
    public int SyncWeightsEvery { get; init; }

    /// <summary>Re-measure each rank's speed and re-split the batch every this many steps; 0 measures the first warm steps only (<c>IDRAK_CLUSTER_REBALANCE_EVERY</c>).</summary>
    public int RebalanceEvery { get; init; }

    /// <summary>
    /// The warm steps (the first, cold step aside) each rank times before the ranks' tokens per second are compared and a
    /// step's rows are split in proportion; 0 keeps equal splits (<c>IDRAK_CLUSTER_REBALANCE_STEPS</c>).
    /// </summary>
    public int RebalanceSteps { get; init; } = 3;

    /// <summary>
    /// How far apart the ranks' measured speeds may be (the fastest over the slowest, minus 1) and still be split equally,
    /// so the noise of equal devices never moves rows between ranks (<c>IDRAK_CLUSTER_REBALANCE_TOLERANCE</c>).
    /// </summary>
    public double RebalanceTolerance { get; init; } = 0.1;

    /// <summary>
    /// Each rank's share of a step's rows set by hand, in rank order (each above 0, scaled to sum to 1), or null: measured
    /// (<see cref="RebalanceSteps"/>, <see cref="RebalanceEvery"/>). Set, nothing is timed for the split, and a list of
    /// another length than the step's group keeps the shares even. A parameters-sharded run (<see cref="Shard"/>) takes it
    /// as its row shares: every rank runs the same passes, each pass's rows split in these proportions
    /// (<see cref="IGradientSync.RowShares"/>) (<c>IDRAK_CLUSTER_ROW_SHARES</c>, "3,2,2,1").
    /// </summary>
    public IReadOnlyList<double>? RowShares { get; init; }

    /// <summary></summary>
    public string? GradientSync { get; init; }

    /// <summary>
    /// The synchronisation a run uses: <see cref="GradientSync"/>, or the one the other settings imply: "local-sgd" when
    /// <see cref="LocalSgdEvery"/> is set, "sharded" when <see cref="Shard"/> is, else "all-reduce".
    /// </summary>
    public string GradientSyncName => GradientSync ?? (LocalSgdEvery > 0 ? "local-sgd" : Shard != ShardMode.None ? "sharded" : "all-reduce");

    /// <summary>How every rank starts from the same values: rank 0's sent to all, or every rank's hash checked (<c>IDRAK_CLUSTER_START</c>: broadcast or check).</summary>
    public StartingState StartingState { get; init; } = StartingState.Broadcast;

    /// <summary>
    /// The state split across ranks, ZeRO-style (<c>IDRAK_CLUSTER_SHARD</c>: none, optimizer, gradients or parameters): each
    /// rank owns the trained parameters of its share and keeps their optimizer state (optimizer), drops the other
    /// parameters' gradients as soon as they are reduced (gradients), and holds only its share's weights, gathering a
    /// layer's just before its forward and backward (parameters). Set, it picks the "sharded" synchronisation.
    /// </summary>
    public ShardMode Shard { get; init; } = ShardMode.None;

    /// <summary>How the model is placed: "single" (all of it on every rank) or "pipeline" (<c>IDRAK_CLUSTER_PLACEMENT</c>).</summary>
    public string Placement { get; init; } = "single";

    /// <summary>Whether <see cref="Placement"/> is "pipeline": each rank holds one stage of the model (plan 23, phase C7).</summary>
    public bool Pipelined => string.Equals(Placement, "pipeline", StringComparison.OrdinalIgnoreCase);

    /// <summary>A pipeline's micro-batches in flight, or null: the gradient accumulation (<c>IDRAK_CLUSTER_MICROBATCHES</c>).</summary>
    public int? MicroBatches { get; init; }

    /// <summary></summary>
    public string Schedule { get; init; } = "gpipe";

    /// <summary>
    /// A pipeline's stages, or null: one stage per rank. With fewer stages than ranks (a divisor of the world size) each stage
    /// is held by world size / stages ranks, data-parallel replicas that reduce that stage's gradients (<c>IDRAK_CLUSTER_STAGES</c>).
    /// </summary>
    public int? Stages { get; init; }

    /// <summary>
    /// How a pipeline's stages are cut when neither <see cref="PipelineCuts"/> nor <see cref="PipelineStageLayers"/> are
    /// given: equal bytes, or in proportion to the ranks' memory (each rank's free memory measured as the ranks joined,
    /// <see cref="ClusterContext.RankMemory"/>, else the topology's declared memory); auto: by the measured memory when every
    /// rank reported it and they differ by more than <see cref="PipelineMemoryTolerance"/>, else by the declared memory when
    /// the topology declares every rank's and they differ, else by bytes (<c>IDRAK_CLUSTER_PIPELINE_BALANCE</c>: auto,
    /// bytes or memory).
    /// </summary>
    public PipelineBalance PipelineBalance { get; init; } = PipelineBalance.Auto;

    /// <summary>
    /// How far apart the ranks' measured memory may be (the most over the least, minus 1) and an automatic cut still gives
    /// the stages equal bytes, so the noise of equal machines never moves a cut (<c>IDRAK_CLUSTER_PIPELINE_MEMORY_TOLERANCE</c>).
    /// </summary>
    public double PipelineMemoryTolerance { get; init; } = 0.1;

    /// <summary>
    /// The top-level modules (layers) each stage of a pipeline holds, set by the user, in stage order (every rank of a stage
    /// holds its stage's), or null: sized by <see cref="PipelineBalance"/>. It overrides the measured memory; the counts add
    /// up to the model's top-level modules (<c>IDRAK_CLUSTER_STAGE_LAYERS</c>, "3,5,2").
    /// </summary>
    public IReadOnlyList<int>? PipelineStageLayers { get; init; }

    /// <summary>
    /// A pipeline's cuts given by hand, or null: measured (<see cref="PipelineBalance"/>): the first top-level module of each
    /// stage after the first, rising (<c>IDRAK_CLUSTER_PIPELINE_CUTS</c>, "3,6").
    /// </summary>
    public IReadOnlyList<int>? PipelineCuts { get; init; }

    /// <summary>The share of a step spent on the network above which the advisor suggests sending less (<c>IDRAK_CLUSTER_SUGGEST_SHARE</c>).</summary>
    public double SuggestShare { get; init; } = 0.2;

    /// <summary>
    /// Whether a run's gradient synchronisation measures its first warm steps for the "cluster" setting advisor (plan 23,
    /// decision 4): null while someone listens at <see cref="Diagnostics.TelemetryLevel.Suggestions"/>, true always, false never
    /// (<c>IDRAK_CLUSTER_SUGGEST</c>: 1 or 0); nothing a run computes changes.
    /// </summary>
    public bool? Suggest { get; init; }

    /// <summary>
    /// The warm steps (the first, cold step aside) the advisor measures before it suggests (<c>IDRAK_CLUSTER_SUGGEST_STEPS</c>).
    /// A step during which a device of the process ran a tuning (<c>Backend.TuningMeasurements</c> moved) is cold (rule 76):
    /// it is counted apart and not used, and the advisor keeps stepping until every rank has these warm steps, up to
    /// <see cref="SuggestMaxSteps"/>.
    /// </summary>
    public int SuggestSteps { get; init; } = 3;

    /// <summary>
    /// The steps the advisor measures at most, warm and cold (the first step aside), before it suggests from the warm ones
    /// it has, or says that it found none (<c>IDRAK_CLUSTER_SUGGEST_MAX_STEPS</c>; at least <see cref="SuggestSteps"/>).
    /// </summary>
    public int SuggestMaxSteps { get; init; } = 20;

    /// <summary>
    /// A replay's: the decisions the replayed run's advisor took (one figures' collective each, from the step its warm
    /// steps could first be done), so the replay takes them at the same steps whatever its own tuning does, and its clocks
    /// are the run's; null outside a replay (or for a log that does not know them: a journal), the advisor deciding as it
    /// measures. Set by the event log (<c>EventLog.AdviceOf</c>), never read from the environment.
    /// </summary>
    public int? SuggestDecisions { get; init; }

    /// <summary>The calibrated link profiles' file, or null for the tuning cache's (<c>IDRAK_CLUSTER_PROFILES_FILE</c>).</summary>
    public string? ProfilesFile { get; init; }

    /// <summary>
    /// The device this rank runs on ("cuda:0", "cpu"), or null: its topology entry's (<c>IDRAK_CLUSTER_DEVICE</c>; set by
    /// <c>idrak cluster start</c> for each process it starts).
    /// </summary>
    public string? Device { get; init; }

    /// <summary>
    /// A name the ranks of one run share, so the files and rendezvous of two runs on one machine never meet (shared-memory
    /// rings are named after it), or null: derived from the coordinator (<c>IDRAK_CLUSTER_RUN</c>; the launchers set a new
    /// one for each run).
    /// </summary>
    public string? RunId { get; init; }

    /// <summary>
    /// The process id of the launcher that started this rank, or null: a rank ends itself when that process is gone, so
    /// no rank outlives its launcher (<c>IDRAK_CLUSTER_PARENT</c>; set by the launchers).
    /// </summary>
    public int? Parent { get; init; }

    /// <summary>The wait before the first retry at the rendezvous, doubled at each later one (<c>IDRAK_CLUSTER_RETRY_DELAY</c>, seconds).</summary>
    public TimeSpan RetryDelay { get; init; } = TimeSpan.FromSeconds(1);

    /// <summary>
    /// The bytes of each shared-memory ring (one per sending rank and receiving rank on a machine); a message larger than
    /// the ring streams through it (<c>IDRAK_CLUSTER_SHM_BYTES</c>).
    /// </summary>
    public long SharedMemoryBytes { get; init; } = 4L << 20;

    /// <summary>The folder the shared-memory rings are mapped from, or null: the system's temporary folder (<c>IDRAK_CLUSTER_SHM_FOLDER</c>).</summary>
    public string? SharedMemoryFolder { get; init; }

    /// <summary>
    /// How long a shared-memory reader with nothing to read (or a writer facing a full ring) spins before it blocks on its
    /// doorbell, which the other side rings; null: what one wake through the doorbell costs on this machine, measured once
    /// per process (spinning longer buys nothing a wake would not give) (<c>IDRAK_CLUSTER_SHM_SPIN</c>, seconds).
    /// </summary>
    public TimeSpan? SharedMemorySpin { get; init; }

    /// <summary>
    /// How often an idle shared-memory reader checks that the processes writing to it are still there (a rank that died
    /// without a goodbye is named within this), and the longest one wait on a doorbell lasts (<c>IDRAK_CLUSTER_SHM_CHECK</c>, seconds).
    /// </summary>
    public TimeSpan SharedMemoryCheck { get; init; } = TimeSpan.FromSeconds(1);

    /// <summary>The simulation's settings.</summary>
    public SimulationOptions Simulation { get; init; } = new();

    /// <summary>
    /// The collective algorithm a group on <paramref name="topology"/> runs: <see cref="Collective"/> when set, else
    /// "hierarchical" when the topology has more than one node (inside each node first, then across), else "ring".
    /// </summary>
    public string CollectiveFor(IClusterTopology topology)
    {
        ArgumentNullException.ThrowIfNull(topology);
        return Collective ?? (topology.Nodes.Count > 1 ? "hierarchical" : "ring");
    }

    /// <summary>The environment variables these options read, in order.</summary>
    public static IReadOnlyList<string> Variables { get; } =
    [
        "IDRAK_CLUSTER_TOPOLOGY", "IDRAK_CLUSTER_NODE", "IDRAK_RANK", "IDRAK_WORLD_SIZE", "IDRAK_COORDINATOR", "IDRAK_CLUSTER_TRANSPORT",
        "IDRAK_CLUSTER_SELECTOR", "IDRAK_CLUSTER_COLLECTIVE", "IDRAK_CLUSTER_KEY", "IDRAK_CLUSTER_PORT", "IDRAK_CLUSTER_TIMEOUT",
        "IDRAK_CLUSTER_RETRIES", "IDRAK_CLUSTER_STOP", "IDRAK_CLUSTER_STOP_EVERY", "IDRAK_CLUSTER_STOP_WAIT", "IDRAK_CLUSTER_CHUNK_BYTES", "IDRAK_CLUSTER_CHUNK_PROBE", "IDRAK_CLUSTER_TUNING_FILE", "IDRAK_CLUSTER_IN_FLIGHT", "IDRAK_CLUSTER_RECEIVE_BYTES", "IDRAK_CLUSTER_SOCKET_BUFFER",
        "IDRAK_CLUSTER_BUCKET_BYTES", "IDRAK_CLUSTER_OVERLAP", "IDRAK_CLUSTER_COMPRESSION", "IDRAK_CLUSTER_MESSAGE_COST", "IDRAK_CLUSTER_TOPK", "IDRAK_CLUSTER_ERROR_FEEDBACK", "IDRAK_CLUSTER_LOCAL_SGD",
        "IDRAK_CLUSTER_SYNC_WEIGHTS", "IDRAK_CLUSTER_REBALANCE_EVERY", "IDRAK_CLUSTER_REBALANCE_STEPS", "IDRAK_CLUSTER_REBALANCE_TOLERANCE", "IDRAK_CLUSTER_ROW_SHARES",
        "IDRAK_CLUSTER_GRADIENT_SYNC", "IDRAK_CLUSTER_START", "IDRAK_CLUSTER_SHARD", "IDRAK_CLUSTER_GATHER_BYTES", "IDRAK_CLUSTER_ASYNC_STAGING",
        "IDRAK_CLUSTER_DEVICE_COLLECTIVES", "IDRAK_CLUSTER_DEVICE_ACTIVATIONS", "IDRAK_CLUSTER_DIRECT_WAKE", "IDRAK_CLUSTER_OWN_TENSORS", "IDRAK_CLUSTER_STREAMED_SAVE",
        "IDRAK_CLUSTER_SHARE_TUNING",
        "IDRAK_CLUSTER_PLACEMENT",
        "IDRAK_CLUSTER_MICROBATCHES", "IDRAK_CLUSTER_SCHEDULE", "IDRAK_CLUSTER_STAGES", "IDRAK_CLUSTER_PIPELINE_BALANCE", "IDRAK_CLUSTER_PIPELINE_CUTS",
        "IDRAK_CLUSTER_PIPELINE_MEMORY_TOLERANCE", "IDRAK_CLUSTER_STAGE_LAYERS", "IDRAK_CLUSTER_SUGGEST_SHARE",
        "IDRAK_CLUSTER_SUGGEST", "IDRAK_CLUSTER_SUGGEST_STEPS", "IDRAK_CLUSTER_SUGGEST_MAX_STEPS",
        "IDRAK_CLUSTER_PROFILES_FILE", "IDRAK_CLUSTER_SEED", "IDRAK_CLUSTER_MODE", "IDRAK_CLUSTER_THROTTLE", "IDRAK_CLUSTER_FAILURES",
        "IDRAK_CLUSTER_REPLAY_STEP", "IDRAK_CLUSTER_CLOCK", "IDRAK_CLUSTER_CARVE_FROM", "IDRAK_CLUSTER_EVENT_LOG", "IDRAK_CLUSTER_EVENT_LOG_FLUSH", "IDRAK_CLUSTER_LOG_TRANSFERS", "IDRAK_CLUSTER_RELEASE_DEVICES",
        "IDRAK_CLUSTER_CONTROL", "IDRAK_CLUSTER_CONTROL_POLL",
        "IDRAK_CLUSTER_DEVICE", "IDRAK_CLUSTER_RUN", "IDRAK_CLUSTER_PARENT", "IDRAK_CLUSTER_RETRY_DELAY", "IDRAK_CLUSTER_SHM_BYTES", "IDRAK_CLUSTER_SHM_FOLDER",
        "IDRAK_CLUSTER_SHM_SPIN", "IDRAK_CLUSTER_SHM_CHECK",
    ];

    /// <summary>
    /// <paramref name="defaults"/> (or the defaults) with what the environment sets (<see cref="Variables"/>). Sizes take a
    /// unit (B, KB, MB, GB, powers of 1,024).
    /// </summary>
    /// <exception cref="ArgumentException">A value that does not parse; the message names the variable and what it takes.</exception>
    public static ClusterOptions FromEnvironment(ClusterOptions? defaults = null) => From(Environment.GetEnvironmentVariable, defaults);

    internal static ClusterOptions From(Func<string, string?> variable, ClusterOptions? defaults)
    {
        var o = defaults ?? new ClusterOptions();
        var s = o.Simulation;
        if (Read(variable, "IDRAK_CLUSTER_TOPOLOGY") is { } topology) o = o with { Topology = topology };
        if (Read(variable, "IDRAK_CLUSTER_NODE") is { } node) o = o with { Node = node };
        if (Read(variable, "IDRAK_RANK") is { } rank) o = o with { Rank = Whole("IDRAK_RANK", rank, 0) };
        if (Read(variable, "IDRAK_WORLD_SIZE") is { } world) o = o with { WorldSize = Whole("IDRAK_WORLD_SIZE", world, 1) };
        if (Read(variable, "IDRAK_COORDINATOR") is { } coordinator) o = o with { Coordinator = coordinator };
        if (Read(variable, "IDRAK_CLUSTER_TRANSPORT") is { } transport) o = o with { Transport = transport };
        if (Read(variable, "IDRAK_CLUSTER_SELECTOR") is { } selector) o = o with { Selector = selector };
        if (Read(variable, "IDRAK_CLUSTER_COLLECTIVE") is { } collective) o = o with { Collective = collective };
        if (variable("IDRAK_CLUSTER_KEY") is { Length: > 0 } key)
        {
            o = o with { Key = key.Length >= ClusterKey.MinimumLength ? ClusterKey.FromText(key) : throw new ArgumentException($"IDRAK_CLUSTER_KEY needs at least {ClusterKey.MinimumLength} characters.") };
        }

        if (Read(variable, "IDRAK_CLUSTER_PORT") is { } port) o = o with { ListenPort = Whole("IDRAK_CLUSTER_PORT", port, 0, 65535) };
        if (Read(variable, "IDRAK_CLUSTER_TIMEOUT") is { } timeout) o = o with { Timeout = TimeSpan.FromSeconds(Number("IDRAK_CLUSTER_TIMEOUT", timeout, "a number of seconds above 0", v => v > 0)) };
        if (Read(variable, "IDRAK_CLUSTER_RETRIES") is { } retries) o = o with { Retries = Whole("IDRAK_CLUSTER_RETRIES", retries, 1) };
        if (Read(variable, "IDRAK_CLUSTER_STOP") is { } stop) o = o with { StopAgreement = stop.Trim() };
        if (Read(variable, "IDRAK_CLUSTER_STOP_EVERY") is { } stopEvery) o = o with { StopEvery = Whole("IDRAK_CLUSTER_STOP_EVERY", stopEvery, 1) };
        if (Read(variable, "IDRAK_CLUSTER_STOP_WAIT") is { } stopWait) o = o with { StopWait = TimeSpan.FromSeconds(Number("IDRAK_CLUSTER_STOP_WAIT", stopWait, "a number of seconds, 0 or more", v => v >= 0)) };
        if (Read(variable, "IDRAK_CLUSTER_CHUNK_BYTES") is { } chunk) o = o with { ChunkBytes = Size("IDRAK_CLUSTER_CHUNK_BYTES", chunk) };
        if (Read(variable, "IDRAK_CLUSTER_CHUNK_PROBE") is { } chunkProbe) o = o with { ChunkProbeBytes = Size("IDRAK_CLUSTER_CHUNK_PROBE", chunkProbe) };
        if (variable("IDRAK_CLUSTER_TUNING_FILE") is { } tuningFile) o = o with { TuningFile = tuningFile.Trim() };
        if (Read(variable, "IDRAK_CLUSTER_IN_FLIGHT") is { } inFlight) o = o with { InFlight = Whole("IDRAK_CLUSTER_IN_FLIGHT", inFlight, 1) };
        if (Read(variable, "IDRAK_CLUSTER_RECEIVE_BYTES") is { } receive) o = o with { ReceiveBytes = Size("IDRAK_CLUSTER_RECEIVE_BYTES", receive) };
        if (Read(variable, "IDRAK_CLUSTER_SOCKET_BUFFER") is { } socket) o = o with { SocketBufferBytes = Size("IDRAK_CLUSTER_SOCKET_BUFFER", socket) };
        if (Read(variable, "IDRAK_CLUSTER_BUCKET_BYTES") is { } bucket) o = o with { BucketBytes = Size("IDRAK_CLUSTER_BUCKET_BYTES", bucket) };
        if (Read(variable, "IDRAK_CLUSTER_OVERLAP") is { } overlap) o = o with { Overlap = Flag("IDRAK_CLUSTER_OVERLAP", overlap) };
        if (Read(variable, "IDRAK_CLUSTER_COMPRESSION") is { } compression) o = o with { Compression = compression };
        if (Read(variable, "IDRAK_CLUSTER_MESSAGE_COST") is { } messageCost) o = o with { MessageCost = TimeSpan.FromSeconds(Number("IDRAK_CLUSTER_MESSAGE_COST", messageCost, "a number of seconds, 0 or more", v => v >= 0)) };

        if (Read(variable, "IDRAK_CLUSTER_TOPK") is { } topK) o = o with { TopK = Number("IDRAK_CLUSTER_TOPK", topK, "a share from 0 to 1", v => v is >= 0 and <= 1) };
        if (Read(variable, "IDRAK_CLUSTER_ERROR_FEEDBACK") is { } feedback) o = o with { ErrorFeedback = Flag("IDRAK_CLUSTER_ERROR_FEEDBACK", feedback) };
        if (Read(variable, "IDRAK_CLUSTER_LOCAL_SGD") is { } localSgd) o = o with { LocalSgdEvery = Whole("IDRAK_CLUSTER_LOCAL_SGD", localSgd, 0) };
        if (Read(variable, "IDRAK_CLUSTER_SYNC_WEIGHTS") is { } sync) o = o with { SyncWeightsEvery = Whole("IDRAK_CLUSTER_SYNC_WEIGHTS", sync, 0) };
        if (Read(variable, "IDRAK_CLUSTER_REBALANCE_EVERY") is { } rebalance) o = o with { RebalanceEvery = Whole("IDRAK_CLUSTER_REBALANCE_EVERY", rebalance, 0) };
        if (Read(variable, "IDRAK_CLUSTER_REBALANCE_STEPS") is { } rebalanceSteps) o = o with { RebalanceSteps = Whole("IDRAK_CLUSTER_REBALANCE_STEPS", rebalanceSteps, 0) };
        if (Read(variable, "IDRAK_CLUSTER_REBALANCE_TOLERANCE") is { } rebalanceTolerance) o = o with { RebalanceTolerance = Number("IDRAK_CLUSTER_REBALANCE_TOLERANCE", rebalanceTolerance, "a number, 0 or more", v => v >= 0) };
        if (Read(variable, "IDRAK_CLUSTER_ROW_SHARES") is { } rowShares)
        {
            o = o with
            {
                RowShares = [.. rowShares.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries)
                    .Select(s => Number("IDRAK_CLUSTER_ROW_SHARES", s, "numbers above 0, one per rank (\"3,2,2,1\")", v => v > 0))],
            };
        }
        if (Read(variable, "IDRAK_CLUSTER_GRADIENT_SYNC") is { } gradientSync) o = o with { GradientSync = gradientSync };
        if (Read(variable, "IDRAK_CLUSTER_START") is { } start) o = o with { StartingState = Choice<StartingState>("IDRAK_CLUSTER_START", start, "broadcast or check") };
        if (Read(variable, "IDRAK_CLUSTER_SHARD") is { } shard) o = o with { Shard = Choice<ShardMode>("IDRAK_CLUSTER_SHARD", shard, "none, optimizer, gradients or parameters") };
        if (Read(variable, "IDRAK_CLUSTER_GATHER_BYTES") is { } gather) o = o with { GatherBytes = Size("IDRAK_CLUSTER_GATHER_BYTES", gather) };
        if (Read(variable, "IDRAK_CLUSTER_ASYNC_STAGING") is { } staging) o = o with { AsyncStaging = Flag("IDRAK_CLUSTER_ASYNC_STAGING", staging) };
        if (Read(variable, "IDRAK_CLUSTER_DEVICE_COLLECTIVES") is { } deviceCollectives) o = o with { DeviceCollectives = Flag("IDRAK_CLUSTER_DEVICE_COLLECTIVES", deviceCollectives) };
        if (Read(variable, "IDRAK_CLUSTER_DEVICE_ACTIVATIONS") is { } deviceActivations) o = o with { DeviceActivations = Flag("IDRAK_CLUSTER_DEVICE_ACTIVATIONS", deviceActivations) };
        if (Read(variable, "IDRAK_CLUSTER_DIRECT_WAKE") is { } directWake) o = o with { DirectWake = Flag("IDRAK_CLUSTER_DIRECT_WAKE", directWake) };
        if (Read(variable, "IDRAK_CLUSTER_OWN_TENSORS") is { } ownTensors) o = o with { OwnTensorsOnly = Flag("IDRAK_CLUSTER_OWN_TENSORS", ownTensors) };
        if (Read(variable, "IDRAK_CLUSTER_STREAMED_SAVE") is { } streamed) o = o with { StreamedSave = Flag("IDRAK_CLUSTER_STREAMED_SAVE", streamed) };
        if (Read(variable, "IDRAK_CLUSTER_SHARE_TUNING") is { } shareTuning) o = o with { ShareTuning = Flag("IDRAK_CLUSTER_SHARE_TUNING", shareTuning) };
        if (Read(variable, "IDRAK_CLUSTER_PLACEMENT") is { } placement)
        {
            o = o with { Placement = placement.ToLowerInvariant() is "single" or "pipeline" ? placement.ToLowerInvariant() : throw Bad("IDRAK_CLUSTER_PLACEMENT", placement, "single or pipeline") };
        }

        if (Read(variable, "IDRAK_CLUSTER_MICROBATCHES") is { } micro) o = o with { MicroBatches = Whole("IDRAK_CLUSTER_MICROBATCHES", micro, 1) };
        if (Read(variable, "IDRAK_CLUSTER_SCHEDULE") is { } schedule) o = o with { Schedule = schedule };
        if (Read(variable, "IDRAK_CLUSTER_STAGES") is { } stages) o = o with { Stages = Whole("IDRAK_CLUSTER_STAGES", stages, 1) };
        if (Read(variable, "IDRAK_CLUSTER_PIPELINE_BALANCE") is { } balance) o = o with { PipelineBalance = Choice<PipelineBalance>("IDRAK_CLUSTER_PIPELINE_BALANCE", balance, "auto, bytes or memory") };
        if (Read(variable, "IDRAK_CLUSTER_PIPELINE_CUTS") is { } cuts)
        {
            o = o with
            {
                PipelineCuts = [.. cuts.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries).Select(c => Whole("IDRAK_CLUSTER_PIPELINE_CUTS", c, 1))],
            };
        }

        if (Read(variable, "IDRAK_CLUSTER_PIPELINE_MEMORY_TOLERANCE") is { } memoryTolerance)
        {
            o = o with { PipelineMemoryTolerance = Number("IDRAK_CLUSTER_PIPELINE_MEMORY_TOLERANCE", memoryTolerance, "a number, 0 or more", v => v >= 0) };
        }

        if (Read(variable, "IDRAK_CLUSTER_STAGE_LAYERS") is { } stageLayers)
        {
            o = o with
            {
                PipelineStageLayers = [.. stageLayers.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries).Select(c => Whole("IDRAK_CLUSTER_STAGE_LAYERS", c, 1))],
            };
        }

        if (Read(variable, "IDRAK_CLUSTER_SUGGEST_SHARE") is { } share) o = o with { SuggestShare = Number("IDRAK_CLUSTER_SUGGEST_SHARE", share, "a share from 0 to 1", v => v is >= 0 and <= 1) };
        if (Read(variable, "IDRAK_CLUSTER_SUGGEST") is { } suggest) o = o with { Suggest = Flag("IDRAK_CLUSTER_SUGGEST", suggest) };
        if (Read(variable, "IDRAK_CLUSTER_SUGGEST_STEPS") is { } suggestSteps) o = o with { SuggestSteps = Whole("IDRAK_CLUSTER_SUGGEST_STEPS", suggestSteps, 1) };
        if (Read(variable, "IDRAK_CLUSTER_SUGGEST_MAX_STEPS") is { } suggestMax) o = o with { SuggestMaxSteps = Whole("IDRAK_CLUSTER_SUGGEST_MAX_STEPS", suggestMax, 1) };
        if (Read(variable, "IDRAK_CLUSTER_PROFILES_FILE") is { } profiles) o = o with { ProfilesFile = profiles };
        if (Read(variable, "IDRAK_CLUSTER_DEVICE") is { } device) o = o with { Device = device };
        if (Read(variable, "IDRAK_CLUSTER_RUN") is { } run) o = o with { RunId = run };
        if (Read(variable, "IDRAK_CLUSTER_PARENT") is { } parent) o = o with { Parent = Whole("IDRAK_CLUSTER_PARENT", parent, 1) };
        if (Read(variable, "IDRAK_CLUSTER_RETRY_DELAY") is { } delay) o = o with { RetryDelay = TimeSpan.FromSeconds(Number("IDRAK_CLUSTER_RETRY_DELAY", delay, "a number of seconds, 0 or more", v => v >= 0)) };
        if (Read(variable, "IDRAK_CLUSTER_SHM_BYTES") is { } shm) o = o with { SharedMemoryBytes = Size("IDRAK_CLUSTER_SHM_BYTES", shm) };
        if (Read(variable, "IDRAK_CLUSTER_SHM_FOLDER") is { } shmFolder) o = o with { SharedMemoryFolder = shmFolder };
        if (Read(variable, "IDRAK_CLUSTER_SHM_SPIN") is { } shmSpin) o = o with { SharedMemorySpin = TimeSpan.FromSeconds(Number("IDRAK_CLUSTER_SHM_SPIN", shmSpin, "a number of seconds, 0 or more", v => v >= 0)) };
        if (Read(variable, "IDRAK_CLUSTER_SHM_CHECK") is { } shmCheck) o = o with { SharedMemoryCheck = TimeSpan.FromSeconds(Number("IDRAK_CLUSTER_SHM_CHECK", shmCheck, "a number of seconds above 0", v => v > 0)) };
        if (Read(variable, "IDRAK_CLUSTER_SEED") is { } seed) s = s with { Seed = int.TryParse(seed, NumberStyles.Integer, CultureInfo.InvariantCulture, out int v) ? v : throw Bad("IDRAK_CLUSTER_SEED", seed, "a whole number") };
        if (Read(variable, "IDRAK_CLUSTER_MODE") is { } mode) s = s with { Mode = Choice<SimulationMode>("IDRAK_CLUSTER_MODE", mode, "in-process or localhost") };
        if (Read(variable, "IDRAK_CLUSTER_THROTTLE") is { } throttle) s = s with { Throttle = Flag("IDRAK_CLUSTER_THROTTLE", throttle) };
        if (Read(variable, "IDRAK_CLUSTER_FAILURES") is { } failures) s = s with { Failures = failures };
        if (Read(variable, "IDRAK_CLUSTER_REPLAY_STEP") is { } step) s = s with { ReplayStep = long.TryParse(step, NumberStyles.None, CultureInfo.InvariantCulture, out long st) ? st : throw Bad("IDRAK_CLUSTER_REPLAY_STEP", step, "a step number, 0 or more") };
        if (Read(variable, "IDRAK_CLUSTER_CLOCK") is { } clock) s = s with { Clock = Choice<ThroughputClock>("IDRAK_CLUSTER_CLOCK", clock, "wall or simulated") };
        if (Read(variable, "IDRAK_CLUSTER_CARVE_FROM") is { } carveFrom) s = s with { CarveFrom = carveFrom };
        if (Read(variable, "IDRAK_CLUSTER_EVENT_LOG") is { } eventLog) s = s with { EventLog = eventLog };
        if (Read(variable, "IDRAK_CLUSTER_EVENT_LOG_FLUSH") is { } flush) s = s with { EventLogFlushSteps = Whole("IDRAK_CLUSTER_EVENT_LOG_FLUSH", flush, 0) };
        if (Read(variable, "IDRAK_CLUSTER_LOG_TRANSFERS") is { } logTransfers) s = s with { LogTransfers = Flag("IDRAK_CLUSTER_LOG_TRANSFERS", logTransfers) };
        if (Read(variable, "IDRAK_CLUSTER_RELEASE_DEVICES") is { } release) s = s with { ReleaseDevices = Flag("IDRAK_CLUSTER_RELEASE_DEVICES", release) };
        if (Read(variable, "IDRAK_CLUSTER_CONTROL") is { } control) s = s with { Control = control };
        if (Read(variable, "IDRAK_CLUSTER_CONTROL_POLL") is { } poll) s = s with { ControlPoll = TimeSpan.FromSeconds(Number("IDRAK_CLUSTER_CONTROL_POLL", poll, "a number of seconds above 0", v => v > 0)) };
        return o with { Simulation = s };
    }

    private static string? Read(Func<string, string?> variable, string name) => variable(name) is { } value && value.Trim() is { Length: > 0 } trimmed ? trimmed : null;

    private static int Whole(string name, string value, int min, int max = int.MaxValue) =>
        int.TryParse(value, NumberStyles.Integer, CultureInfo.InvariantCulture, out int v) && v >= min && v <= max
            ? v
            : throw Bad(name, value, max == int.MaxValue ? $"a whole number, {min} or more" : $"a whole number from {min} to {max}");

    private static double Number(string name, string value, string expected, Func<double, bool> valid) =>
        double.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out double v) && double.IsFinite(v) && valid(v) ? v : throw Bad(name, value, expected);

    private static long Size(string name, string value)
    {
        try
        {
            return ClusterTopology.ParseMemory(value) is > 0 and var bytes ? bytes : throw Bad(name, value, "a size above 0 (B, KB, MB, GB)");
        }
        catch (FormatException)
        {
            throw Bad(name, value, "a size (B, KB, MB, GB, powers of 1,024)");
        }
    }

    private static bool Flag(string name, string value) => value.ToLowerInvariant() switch
    {
        "1" or "true" or "on" => true,
        "0" or "false" or "off" => false,
        _ => throw Bad(name, value, "1 or 0"),
    };

    private static T Choice<T>(string name, string value, string expected)
        where T : struct, Enum =>
        Enum.TryParse<T>(value.Replace("-", "", StringComparison.Ordinal), ignoreCase: true, out var v) && Enum.IsDefined(v) && !char.IsAsciiDigit(value[0])
            ? v
            : throw Bad(name, value, expected);

    private static ArgumentException Bad(string name, string value, string expected) => new($"{name}={value} is not {expected}.");
}
