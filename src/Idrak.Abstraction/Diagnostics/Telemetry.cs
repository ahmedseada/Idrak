// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using System.Runtime.CompilerServices;

namespace Idrak.Abstraction.Diagnostics;

/// <summary>Which kinds of telemetry a hook wants. Sources that nobody asked for are never produced.</summary>
[Flags]
public enum TelemetryLevel
{
    /// <summary>Nothing.</summary>
    None = 0,

    /// <summary>Training start and end, and one summary per epoch (loss, validation loss, metrics, throughput, memory).</summary>
    Training = 1 << 0,

    /// <summary>One event per optimizer step with the batch loss. Reading the loss synchronizes the GPU once per batch.</summary>
    Batches = 1 << 1,

    /// <summary>Gradient L2 norm on every batch event (costs extra kernels and a synchronization per batch).</summary>
    Gradients = 1 << 2,

    /// <summary>Every module's forward pass, with shapes and timing.</summary>
    Layers = 1 << 3,

    /// <summary>Every tensor operation, forward and backward, with shapes and timing. Very verbose.</summary>
    Operations = 1 << 4,

    /// <summary>
    /// Every <see cref="Module.Predict(Tensor)"/> call: batch size, latency and throughput; and each stage of reading an
    /// answer (<see cref="InferenceStage"/>: an image decoded, transformed and encoded, the prompt's pass, each chunk of
    /// decoding, a step recorded as a graph, each cache allocated). <see cref="Stages"/> gives the stages alone, without
    /// the wait for the device each <c>Predict</c> event costs.
    /// </summary>
    Inference = 1 << 5,

    /// <summary>Every tool call made during a chat (<c>Generation.ToolRegistry</c>): name, duration, outcome.</summary>
    Tools = 1 << 6,

    /// <summary>Inference-engine events (<c>Inference.InferenceEngine</c>): model loaded or unloaded, request completed or rejected.</summary>
    Engine = 1 << 7,

    /// <summary>
    /// Device failures (<see cref="DeviceFailed"/>): a GPU error, and an operation retried on the CPU; and the first host
    /// fallback of each operation on a device (<see cref="HostFallback"/>); and each tuning a device measured
    /// (<see cref="TuningCompleted"/>: once per shape class, where a run's early steps spend their time); and each kernel
    /// set a device loads (<see cref="KernelsLoaded"/>: cold apart from warm). Rare; the built-in
    /// <see cref="ConsoleLogger"/> and <see cref="JsonLinesLogger"/> always include it.
    /// </summary>
    Devices = 1 << 8,

    /// <summary>
    /// The override loop (<see cref="Abstraction.Overrides"/>): every failure of an app's implementation (reaching the
    /// caller with a hint, or answered by the library default), and every call compared under <see cref="SlotPolicy.Shadow"/>.
    /// </summary>
    Overrides = 1 << 9,

    /// <summary>
    /// Settings suggested from what the device reports and what a run measured (<see cref="SettingSuggestion"/>: a vision
    /// reader's encoder and prompt precision where the device has tensor cores, the pages that fit together, the cache's
    /// and the weights' format). Each once per reader; the built-in <see cref="ConsoleLogger"/> and
    /// <see cref="JsonLinesLogger"/> always include them.
    /// </summary>
    Suggestions = 1 << 10,

    /// <summary>
    /// A cluster's traffic: every transfer and collective with its wall and simulated time and the time blocked
    /// on the slowest rank, the transport chosen for each pair, ranks joining, slowing, dropping and finishing, each fault
    /// a simulation injected (with its seed and step, to replay it), and each link profile a calibration corrected.
    /// </summary>
    Network = 1 << 11,

    /// <summary>
    /// The stages of reading an answer alone (<see cref="InferenceStage"/>: the prompt's pass and its pieces, each chunk of
    /// decoding, a step recorded as a graph, each cache allocated, an image or a sound decoded and encoded), without the
    /// per-call <see cref="InferenceCompleted"/> of <see cref="Inference"/>, which waits for the device after every
    /// <c>Module.Predict</c>: listening here leaves a run's timing as it is (the profile probe "inference").
    /// </summary>
    Stages = 1 << 12,

    /// <summary>
    /// The Model Context Protocol (Idrak.Mcp, <see cref="McpEvent"/>): sessions opened and closed, requests received and
    /// answered (method, tool, HTTP status, bytes, time), server tool calls started, finished, cancelled or failed,
    /// requests refused (401, 403, 404, 413, 503, ...) with their reason, and the cancellations a client sends.
    /// </summary>
    Mcp = 1 << 13,

    /// <summary>
    /// Loaded models sharing a device (<see cref="DeviceShareEvent"/>): each one that joins or leaves, every byte one gives back for
    /// another and takes back, and every wait and pause for it. Nothing is measured for it beyond what the sharing itself measures.
    /// </summary>
    Sharing = 1 << 14,

    /// <summary>Everything.</summary>
    All = Training | Batches | Gradients | Layers | Operations | Inference | Tools | Engine | Devices | Overrides | Suggestions | Network | Stages | Mcp | Sharing,
}

/// <summary>
/// Receives telemetry. Implement only the methods you need; the others default to no-ops.
/// Hooks are called synchronously on the thread doing the work, so keep them fast, or use
/// <see cref="ChannelTelemetry"/> to hand events to a background consumer.
/// </summary>
public interface ITelemetryHook
{
    /// <summary>The events this hook wants. Read once, when the hook is subscribed.</summary>
    TelemetryLevel Levels { get; }

    /// <summary>A <c>Training.Trainer</c> started fitting.</summary>
    void OnTrainingStarted(in TrainingStarted e)
    {
    }

    /// <summary>An optimizer step finished (<see cref="TelemetryLevel.Batches"/>).</summary>
    void OnBatchCompleted(in BatchCompleted e)
    {
    }

    /// <summary>An epoch (including validation) finished.</summary>
    void OnEpochCompleted(in EpochCompleted e)
    {
    }

    /// <summary>Fitting finished, normally or by early stopping.</summary>
    void OnTrainingCompleted(in TrainingCompleted e)
    {
    }

    /// <summary>A module's forward pass finished (<see cref="TelemetryLevel.Layers"/>).</summary>
    void OnLayerForward(in LayerForward e)
    {
    }

    /// <summary>A tensor operation or its gradient finished (<see cref="TelemetryLevel.Operations"/>).</summary>
    void OnOperation(in OperationCompleted e)
    {
    }

    /// <summary>An inference call finished (<see cref="TelemetryLevel.Inference"/>).</summary>
    void OnInference(in InferenceCompleted e)
    {
    }

    /// <summary>A tool call finished (<see cref="TelemetryLevel.Tools"/>).</summary>
    void OnToolCall(in ToolCallCompleted e)
    {
    }

    /// <summary>A stage of reading an answer finished: an image decoded, encoded, the prompt's pass, a chunk of decoding (<see cref="TelemetryLevel.Inference"/>).</summary>
    void OnInferenceStage(in InferenceStage e)
    {
    }

    /// <summary>A context opened from a paged key/value cache: the pages in use, shared and the bytes saved (<see cref="TelemetryLevel.Inference"/>).</summary>
    void OnKeyValuePages(in KeyValuePagesReported e)
    {
    }

    /// <summary>The inference engine loaded or unloaded a model, or completed or rejected a request (<see cref="TelemetryLevel.Engine"/>).</summary>
    void OnEngine(in EngineEvent e)
    {
    }

    /// <summary>A device failed, or an operation was retried on the CPU after its kernel failed (<see cref="TelemetryLevel.Devices"/>).</summary>
    void OnDeviceFailed(in DeviceFailed e)
    {
    }

    /// <summary>An operation ran through the host fallback on a device for the first time (<see cref="TelemetryLevel.Devices"/>).</summary>
    void OnHostFallback(in HostFallback e)
    {
    }

    /// <summary>The dispatcher converted an operation's storage to the element type the device's kernel takes (<see cref="TelemetryLevel.Devices"/>).</summary>
    void OnElementsConverted(in ElementsConverted e)
    {
    }

    /// <summary>A load chose the element type its run computes in, and how (<see cref="TelemetryLevel.Devices"/>).</summary>
    void OnElementTypeChosen(in ElementTypeChosen e)
    {
    }

    /// <summary>A load kept weights in their file's format or expanded them, with their bytes (<see cref="TelemetryLevel.Devices"/>).</summary>
    void OnWeightsKept(in WeightsKept e)
    {
    }

    /// <summary>A device measured an operation's candidates at a new shape class and kept the fastest (<see cref="TelemetryLevel.Devices"/>).</summary>
    void OnTuning(in TuningCompleted e)
    {
    }

    /// <summary>A device that records graphs could not record a piece of work, which then runs as ordinary steps (<see cref="TelemetryLevel.Devices"/>).</summary>
    void OnGraphRecordingFailed(in GraphRecordingFailed e)
    {
    }

    /// <summary>A device was described for a listing, cold (its backend started) or warm (<see cref="TelemetryLevel.Devices"/>).</summary>
    void OnDeviceListed(in DeviceListed e)
    {
    }

    /// <summary>A device loaded its kernel set, from the kernel cache or made first (<see cref="TelemetryLevel.Devices"/>).</summary>
    void OnKernelsLoaded(in KernelsLoaded e)
    {
    }

    /// <summary>An app's implementation of a slot threw: the error reached the caller, or the library default answered (<see cref="TelemetryLevel.Overrides"/>).</summary>
    void OnOverrideFailed(in OverrideFailed e)
    {
    }

    /// <summary>A call of a <see cref="SlotPolicy.Shadow"/> slot ran both implementations and compared them (<see cref="TelemetryLevel.Overrides"/>).</summary>
    void OnOverrideCompared(in OverrideCompared e)
    {
    }

    /// <summary>A setting was suggested from the device's capabilities and a run's figures (<see cref="TelemetryLevel.Suggestions"/>).</summary>
    void OnSuggestion(in SettingSuggestion e)
    {
    }

    /// <summary>A training step ran out of memory and runs again another way (<see cref="TelemetryLevel.Devices"/>).</summary>
    void OnOutOfMemoryRecovered(in OutOfMemoryRecovered e)
    {
    }

    /// <summary>A transfer between two ranks completed (<see cref="TelemetryLevel.Network"/>).</summary>
    void OnTransfer(in TransferCompleted e)
    {
    }

    /// <summary>A collective operation completed on a rank (<see cref="TelemetryLevel.Network"/>).</summary>
    void OnCollective(in CollectiveCompleted e)
    {
    }

    /// <summary>A gradient synchronisation finished a training step on a rank (<see cref="TelemetryLevel.Network"/>).</summary>
    void OnGradientSync(in GradientsSynced e)
    {
    }

    /// <summary>A pipeline stage finished a training step on a rank (<see cref="TelemetryLevel.Network"/>).</summary>
    void OnPipelineStep(in PipelineStepped e)
    {
    }

    /// <summary>A transport was chosen for a pair of ranks (<see cref="TelemetryLevel.Network"/>).</summary>
    void OnTransportChosen(in TransportChosen e)
    {
    }

    /// <summary>A rank of a pipeline took its stage: its measured memory, the stage's layers and why (<see cref="TelemetryLevel.Network"/>).</summary>
    void OnPipelinePlaced(in PipelineStagePlaced e)
    {
    }

    /// <summary>A rank of a cluster run took rank 0's measured kernel choices, or kept its own (<see cref="TelemetryLevel.Network"/>).</summary>
    void OnChoicesShared(in MeasuredChoicesShared e)
    {
    }

    /// <summary>A rank joined, slowed, dropped, rejoined or finished (<see cref="TelemetryLevel.Network"/>).</summary>
    void OnRankState(in RankStateChanged e)
    {
    }

    /// <summary>A simulation injected a fault (<see cref="TelemetryLevel.Network"/>).</summary>
    void OnFault(in FaultInjected e)
    {
    }

    /// <summary>A calibration corrected a link profile (<see cref="TelemetryLevel.Network"/>).</summary>
    void OnCalibrated(in ProfileCalibrated e)
    {
    }

    /// <summary>An MCP server or client reported a session, request, tool call, refusal or cancellation (<see cref="TelemetryLevel.Mcp"/>).</summary>
    void OnMcp(in McpEvent e)
    {
    }

    /// <summary>Loaded models shared a device: one joined, gave memory back, took it back, waited, paused or left (<see cref="TelemetryLevel.Sharing"/>).</summary>
    void OnDeviceShare(in DeviceShareEvent e)
    {
    }
}

/// <summary>
/// The telemetry hub. Library code publishes here; hooks subscribe here.
/// With no subscribers every publishing site costs one static field read and a bitwise AND.
/// </summary>
/// <example>
/// <code>
/// using var console = Telemetry.Subscribe(new ConsoleLogger(TelemetryLevel.Training));
/// using var file = Telemetry.Subscribe(new JsonLinesLogger("training.jsonl", TelemetryLevel.Training | TelemetryLevel.Batches));
/// </code>
/// </example>
public static class Telemetry
{
    private static readonly Lock SubscriptionLock = new();
    private static ITelemetryHook[] s_hooks = [];
    private static TelemetryLevel s_levels;

    [ThreadStatic]
    private static int t_layerDepth;

    /// <summary>The union of the levels of all subscribed hooks.</summary>
    public static TelemetryLevel ActiveLevels => s_levels;

    /// <summary>
    /// GPU work runs asynchronously, so by default layer and operation timings measure launch time.
    /// Set this to synchronize the device before each measurement for true execution times
    /// (slower; for profiling only).
    /// </summary>
    public static bool SynchronizeForTiming { get; set; }

    /// <summary>Starts a <see cref="TelemetryBuilder"/>: add hooks, then <see cref="TelemetryBuilder.Start"/> subscribes them all.</summary>
    public static TelemetryBuilder Configure() => new();

    /// <summary>Starts sending events to <paramref name="hook"/>. Dispose the result to unsubscribe.</summary>
    public static IDisposable Subscribe(ITelemetryHook hook)
    {
        ArgumentNullException.ThrowIfNull(hook);
        lock (SubscriptionLock)
        {
            s_hooks = [.. s_hooks, hook];
            Recompute();
        }

        return new Subscription(hook);
    }

    /// <summary>Whether any subscriber wants <paramref name="level"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool IsEnabled(TelemetryLevel level) => (s_levels & level) != 0;

    private static void Unsubscribe(ITelemetryHook hook)
    {
        lock (SubscriptionLock)
        {
            s_hooks = [.. s_hooks.Where(h => !ReferenceEquals(h, hook))];
            Recompute();
        }
    }

    private static void Recompute()
    {
        var levels = TelemetryLevel.None;
        foreach (var h in s_hooks)
        {
            levels |= h.Levels;
        }

        s_levels = levels;
    }

    /// <summary>Returns a start timestamp when <paramref name="level"/> is enabled, otherwise 0.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static long Start(TelemetryLevel level) => IsEnabled(level) ? Stopwatch.GetTimestamp() : 0;

    /// <summary>
    /// The start of a stage of reading an answer (<see cref="InferenceStage(InferenceStageKind, Device?, long, long, long, int, int, int)"/>):
    /// a timestamp when a hook listens at <see cref="TelemetryLevel.Inference"/> or <see cref="TelemetryLevel.Stages"/>,
    /// otherwise 0 (one static read and a bitwise AND).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static long StartStage() => Start(TelemetryLevel.Inference | TelemetryLevel.Stages);

    internal static TimeSpan Elapsed(long start, Device? device)
    {
        if (SynchronizeForTiming)
        {
            device?.Synchronize();
        }

        return Stopwatch.GetElapsedTime(start);
    }

    /// <summary>Reports that a training run started, to the hooks listening at <see cref="TelemetryLevel.Training"/>.</summary>
    public static void TrainingStarted(in TrainingStarted e)
    {
        foreach (var h in s_hooks)
        {
            if ((h.Levels & TelemetryLevel.Training) != 0)
            {
                h.OnTrainingStarted(in e);
            }
        }
    }

    /// <summary>Reports a finished training batch, to the hooks listening at <see cref="TelemetryLevel.Batches"/>.</summary>
    public static void BatchCompleted(in BatchCompleted e)
    {
        foreach (var h in s_hooks)
        {
            if ((h.Levels & TelemetryLevel.Batches) != 0)
            {
                h.OnBatchCompleted(in e);
            }
        }
    }

    /// <summary>Reports a finished epoch, to the hooks listening at <see cref="TelemetryLevel.Training"/>.</summary>
    public static void EpochCompleted(in EpochCompleted e)
    {
        foreach (var h in s_hooks)
        {
            if ((h.Levels & TelemetryLevel.Training) != 0)
            {
                h.OnEpochCompleted(in e);
            }
        }
    }

    /// <summary>Reports that a training run ended, to the hooks listening at <see cref="TelemetryLevel.Training"/>.</summary>
    public static void TrainingCompleted(in TrainingCompleted e)
    {
        foreach (var h in s_hooks)
        {
            if ((h.Levels & TelemetryLevel.Training) != 0)
            {
                h.OnTrainingCompleted(in e);
            }
        }
    }

    /// <summary>Reports a finished tool call, to the hooks listening at <see cref="TelemetryLevel.Tools"/>.</summary>
    public static void ToolCall(in ToolCallCompleted e)
    {
        foreach (var h in s_hooks)
        {
            if ((h.Levels & TelemetryLevel.Tools) != 0)
            {
                h.OnToolCall(in e);
            }
        }
    }

    /// <summary>Reports what a paged key/value cache holds as a context opens from it, to the hooks listening at <see cref="TelemetryLevel.Inference"/>; check <see cref="IsEnabled"/> first.</summary>
    public static void KeyValuePages(in KeyValuePagesReported e)
    {
        foreach (var h in s_hooks)
        {
            if ((h.Levels & TelemetryLevel.Inference) != 0)
            {
                h.OnKeyValuePages(in e);
            }
        }
    }

    /// <summary>
    /// Reports a stage of reading an answer that began at <paramref name="start"/> (<see cref="StartStage"/>; 0 when nobody
    /// listened then, and nothing is reported), to the hooks listening at <see cref="TelemetryLevel.Inference"/> or
    /// <see cref="TelemetryLevel.Stages"/>: its duration to now (the device's queued work waited for first under
    /// <see cref="SynchronizeForTiming"/>), what it counts, its bytes, the rows read together and, for a prompt's pass,
    /// the pieces it went through and their positions.
    /// </summary>
    public static void InferenceStage(InferenceStageKind stage, Device? device, long start, long count = 0, long bytes = 0, int rows = 1, int pieces = 1, int pieceSize = 0)
    {
        if (start == 0)
        {
            return;
        }

        var e = new InferenceStage(stage, device?.Backend.Kind ?? "cpu", Elapsed(start, device), count, bytes, rows, pieces, pieceSize);
        foreach (var h in s_hooks)
        {
            if ((h.Levels & (TelemetryLevel.Inference | TelemetryLevel.Stages)) != 0)
            {
                h.OnInferenceStage(in e);
            }
        }
    }

    /// <summary>Reports a suggested setting, to the hooks listening at <see cref="TelemetryLevel.Suggestions"/>.</summary>
    public static void Suggestion(in SettingSuggestion e)
    {
        foreach (var h in s_hooks)
        {
            if ((h.Levels & TelemetryLevel.Suggestions) != 0)
            {
                h.OnSuggestion(in e);
            }
        }
    }

    /// <summary>Reports a transfer between two ranks, to the hooks listening at <see cref="TelemetryLevel.Network"/>; check <see cref="IsEnabled"/> first.</summary>
    public static void Transfer(in TransferCompleted e)
    {
        foreach (var h in s_hooks)
        {
            if ((h.Levels & TelemetryLevel.Network) != 0)
            {
                h.OnTransfer(in e);
            }
        }
    }

    /// <summary>Reports a collective operation on a rank, to the hooks listening at <see cref="TelemetryLevel.Network"/>; check <see cref="IsEnabled"/> first.</summary>
    public static void Collective(in CollectiveCompleted e)
    {
        foreach (var h in s_hooks)
        {
            if ((h.Levels & TelemetryLevel.Network) != 0)
            {
                h.OnCollective(in e);
            }
        }
    }

    /// <summary>Reports the transport chosen for a pair of ranks, to the hooks listening at <see cref="TelemetryLevel.Network"/>.</summary>
    public static void TransportChosen(in TransportChosen e)
    {
        foreach (var h in s_hooks)
        {
            if ((h.Levels & TelemetryLevel.Network) != 0)
            {
                h.OnTransportChosen(in e);
            }
        }
    }

    /// <summary>Reports a pipeline rank's stage, its measured memory and why, to the hooks listening at <see cref="TelemetryLevel.Network"/>; check <see cref="IsEnabled"/> first.</summary>
    public static void PipelinePlaced(in PipelineStagePlaced e)
    {
        foreach (var h in s_hooks)
        {
            if ((h.Levels & TelemetryLevel.Network) != 0)
            {
                h.OnPipelinePlaced(in e);
            }
        }
    }

    /// <summary>Reports whether a rank took rank 0's measured choices, to the hooks listening at <see cref="TelemetryLevel.Network"/>.</summary>
    public static void ChoicesShared(in MeasuredChoicesShared e)
    {
        foreach (var h in s_hooks)
        {
            if ((h.Levels & TelemetryLevel.Network) != 0)
            {
                h.OnChoicesShared(in e);
            }
        }
    }

    /// <summary>Reports a rank's change of state, to the hooks listening at <see cref="TelemetryLevel.Network"/>.</summary>
    public static void RankState(in RankStateChanged e)
    {
        foreach (var h in s_hooks)
        {
            if ((h.Levels & TelemetryLevel.Network) != 0)
            {
                h.OnRankState(in e);
            }
        }
    }

    /// <summary>Reports a fault a simulation injected, to the hooks listening at <see cref="TelemetryLevel.Network"/>.</summary>
    public static void Fault(in FaultInjected e)
    {
        foreach (var h in s_hooks)
        {
            if ((h.Levels & TelemetryLevel.Network) != 0)
            {
                h.OnFault(in e);
            }
        }
    }

    /// <summary>Reports a training step's gradient synchronisation on a rank, to the hooks listening at <see cref="TelemetryLevel.Network"/>; check <see cref="IsEnabled"/> first.</summary>
    public static void GradientSync(in GradientsSynced e)
    {
        foreach (var h in s_hooks)
        {
            if ((h.Levels & TelemetryLevel.Network) != 0)
            {
                h.OnGradientSync(in e);
            }
        }
    }

    /// <summary>Reports a pipeline stage's training step on a rank, to the hooks listening at <see cref="TelemetryLevel.Network"/>; check <see cref="IsEnabled"/> first.</summary>
    public static void PipelineStep(in PipelineStepped e)
    {
        foreach (var h in s_hooks)
        {
            if ((h.Levels & TelemetryLevel.Network) != 0)
            {
                h.OnPipelineStep(in e);
            }
        }
    }

    /// <summary>Reports a link profile a calibration corrected, to the hooks listening at <see cref="TelemetryLevel.Network"/>.</summary>
    public static void Calibrated(in ProfileCalibrated e)
    {
        foreach (var h in s_hooks)
        {
            if ((h.Levels & TelemetryLevel.Network) != 0)
            {
                h.OnCalibrated(in e);
            }
        }
    }

    /// <summary>Reports an MCP event, to the hooks listening at <see cref="TelemetryLevel.Mcp"/>; check <see cref="IsEnabled"/> first.</summary>
    public static void Mcp(in McpEvent e)
    {
        foreach (var h in s_hooks)
        {
            if ((h.Levels & TelemetryLevel.Mcp) != 0)
            {
                h.OnMcp(in e);
            }
        }
    }

    /// <summary>Reports a step of loaded models sharing a device, to the hooks listening at <see cref="TelemetryLevel.Sharing"/>; check <see cref="IsEnabled"/> first.</summary>
    public static void DeviceShare(in DeviceShareEvent e)
    {
        foreach (var h in s_hooks)
        {
            if ((h.Levels & TelemetryLevel.Sharing) != 0)
            {
                h.OnDeviceShare(in e);
            }
        }
    }

    /// <summary>Reports an inference-engine event, to the hooks listening at <see cref="TelemetryLevel.Engine"/>.</summary>
    public static void Engine(in EngineEvent e)
    {
        foreach (var h in s_hooks)
        {
            if ((h.Levels & TelemetryLevel.Engine) != 0)
            {
                h.OnEngine(in e);
            }
        }
    }

    /// <summary>Reports a training step that ran out of memory and runs again another way, to the hooks listening at <see cref="TelemetryLevel.Devices"/>.</summary>
    public static void OutOfMemoryRecovered(in OutOfMemoryRecovered e)
    {
        foreach (var h in s_hooks)
        {
            if ((h.Levels & TelemetryLevel.Devices) != 0)
            {
                h.OnOutOfMemoryRecovered(in e);
            }
        }
    }

    /// <summary>Reports a device failure, to the hooks listening at <see cref="TelemetryLevel.Devices"/>.</summary>
    public static void DeviceFailed(in DeviceFailed e)
    {
        foreach (var h in s_hooks)
        {
            if ((h.Levels & TelemetryLevel.Devices) != 0)
            {
                h.OnDeviceFailed(in e);
            }
        }
    }

    internal static void HostFallback(in HostFallback e)
    {
        foreach (var h in s_hooks)
        {
            if ((h.Levels & TelemetryLevel.Devices) != 0)
            {
                h.OnHostFallback(in e);
            }
        }
    }

    internal static void ElementsConverted(in ElementsConverted e)
    {
        foreach (var h in s_hooks)
        {
            if ((h.Levels & TelemetryLevel.Devices) != 0)
            {
                h.OnElementsConverted(in e);
            }
        }
    }

    internal static void WeightsKept(in WeightsKept e)
    {
        foreach (var h in s_hooks)
        {
            if ((h.Levels & TelemetryLevel.Devices) != 0)
            {
                h.OnWeightsKept(in e);
            }
        }
    }

    internal static void ElementTypeChosen(in ElementTypeChosen e)
    {
        foreach (var h in s_hooks)
        {
            if ((h.Levels & TelemetryLevel.Devices) != 0)
            {
                h.OnElementTypeChosen(in e);
            }
        }
    }

    internal static void Tuning(in TuningCompleted e)
    {
        foreach (var h in s_hooks)
        {
            if ((h.Levels & TelemetryLevel.Devices) != 0)
            {
                h.OnTuning(in e);
            }
        }
    }

    /// <summary>Reports a device's kernel set loaded (from the cache or made first), to the hooks listening at <see cref="TelemetryLevel.Devices"/>.</summary>
    public static void KernelsLoaded(in KernelsLoaded e)
    {
        foreach (var h in s_hooks)
        {
            if ((h.Levels & TelemetryLevel.Devices) != 0)
            {
                h.OnKernelsLoaded(in e);
            }
        }
    }

    /// <summary>Reports a device described for a listing (cold or warm), to the hooks listening at <see cref="TelemetryLevel.Devices"/>.</summary>
    public static void DeviceListed(in DeviceListed e)
    {
        foreach (var h in s_hooks)
        {
            if ((h.Levels & TelemetryLevel.Devices) != 0)
            {
                h.OnDeviceListed(in e);
            }
        }
    }

    /// <summary>Reports a graph recording that failed (the work runs as ordinary steps), to the hooks listening at <see cref="TelemetryLevel.Devices"/>.</summary>
    public static void GraphRecordingFailed(in GraphRecordingFailed e)
    {
        foreach (var h in s_hooks)
        {
            if ((h.Levels & TelemetryLevel.Devices) != 0)
            {
                h.OnGraphRecordingFailed(in e);
            }
        }
    }

    internal static void OverrideFailed(in OverrideFailed e)
    {
        foreach (var h in s_hooks)
        {
            if ((h.Levels & TelemetryLevel.Overrides) != 0)
            {
                h.OnOverrideFailed(in e);
            }
        }
    }

    internal static void OverrideCompared(in OverrideCompared e)
    {
        foreach (var h in s_hooks)
        {
            if ((h.Levels & TelemetryLevel.Overrides) != 0)
            {
                h.OnOverrideCompared(in e);
            }
        }
    }

    internal static void Inference(in InferenceCompleted e)
    {
        foreach (var h in s_hooks)
        {
            if ((h.Levels & TelemetryLevel.Inference) != 0)
            {
                h.OnInference(in e);
            }
        }
    }

    internal static int EnterLayer() => t_layerDepth++;

    internal static void LeaveLayer(int depth) => t_layerDepth = depth;

    internal static void LayerForward(Module module, Tensor input, Tensor output, long start, int depth)
    {
        t_layerDepth = depth;
        var e = new LayerForward(module.DisplayName, module.GetType().Name, depth, input.Shape.ToArray(), output.Shape.ToArray(),
            Elapsed(start, output.Device), output.Device, module.IsTraining);
        foreach (var h in s_hooks)
        {
            if ((h.Levels & TelemetryLevel.Layers) != 0)
            {
                h.OnLayerForward(in e);
            }
        }
    }

    internal static void Operation(string name, Tensor output, long start, bool backward)
    {
        var e = new OperationCompleted(name, backward, output.Shape.ToArray(), output.Size, output.Device, Elapsed(start, output.Device));
        foreach (var h in s_hooks)
        {
            if ((h.Levels & TelemetryLevel.Operations) != 0)
            {
                h.OnOperation(in e);
            }
        }
    }

    private sealed class Subscription(ITelemetryHook hook) : IDisposable
    {
        private int _disposed;

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _disposed, 1) == 0)
            {
                Unsubscribe(hook);
            }
        }
    }
}
