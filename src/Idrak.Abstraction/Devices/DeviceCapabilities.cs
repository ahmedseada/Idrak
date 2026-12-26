// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Abstraction.Devices;

// The optional capabilities of a device (plan 33), each an interface a backend implements or not. Backend reads which
// of them a device implements once, when it starts (rule 75): its operations then reach the device's kernels through
// that interface, and the questions callers ask (Backend.SupportsGraphs, Backend.FusedKernels)
// follow from it, so no flag has to agree with members that throw or return false by default.
// A capability's members are named apart from every member of Backend (Backend's operations take the bare names and
// their forwards the Kernel suffix; a capability's kernels take Try, its other members names of their own). Backend's
// members are public, so where a backend left a capability's member out, C# would make Backend's member of the same name
// and signature the implementation, and that member forwards to the capability: a call that never returns. Apart, a
// member left out is a build error or the interface's own default. The test "device contracts: no member of a
// capability" holds every capability a backend implements to it.

/// <summary>
/// Recording work as a graph and replaying it (<c>ComputeGraph</c>): between <see cref="BeginCapture"/> and
/// <see cref="EndCapture"/> the device records what the recording thread queues instead of running it.
/// <see cref="Backend.SupportsGraphs"/> is true for a device that implements it (and has <see cref="CaptureEnabled"/>).
/// </summary>
public interface IGraphCaptureBackend
{
    /// <summary>
    /// Whether recording is on now: true unless a setting of the device turns it off for a while (a diagnostic run that
    /// checks every kernel's output, which a recorded kernel has not produced yet), or the device runs its steps as they are
    /// for now (its choice: a tie re-timed in the steps themselves, or steps faster live than replayed), the steps refused
    /// then going stale once <see cref="RecordingEpoch"/> moves. Default: true.
    /// </summary>
    bool CaptureEnabled => true;

    /// <summary>Starts recording all subsequent work on this device instead of running it.</summary>
    void BeginCapture();

    /// <summary>Stops recording and returns a replayable graph plus the device blocks it owns.</summary>
    (IntPtr Executable, IntPtr Graph, List<Storage> Owned) EndCapture();

    /// <summary>Stops recording after a failure, discarding the partial graph; returns the blocks it owned.</summary>
    List<Storage> AbortCapture();

    /// <summary>Runs a graph returned by <see cref="EndCapture"/> again (its storages hold the inputs of the run).</summary>
    void ReplayGraph(IntPtr executable);

    /// <summary>
    /// Runs a graph returned by <see cref="EndCapture"/> (<paramref name="executable"/>, recorded as <paramref name="graph"/>)
    /// <paramref name="times"/> times in turn. Default: as many launches of it. A device that runs a loop of a graph by
    /// itself (a conditional node repeating it while a counter it keeps lasts) may run them by one launch instead, as its
    /// measured choice; <paramref name="loop"/> is what it keeps for the graph's loop between calls (null at the first),
    /// freed by <see cref="DestroyLoop"/> before the graph.
    /// </summary>
    void ReplayGraph(IntPtr executable, IntPtr graph, int times, ref object? loop)
    {
        for (int i = 0; i < times; i++)
        {
            ReplayGraph(executable);
        }
    }

    /// <summary>Frees what <see cref="ReplayGraph(IntPtr, IntPtr, int, ref object?)"/> kept for a graph's loop.</summary>
    void DestroyLoop(object loop)
    {
    }

    /// <summary>Frees a graph returned by <see cref="EndCapture"/>.</summary>
    void DestroyGraph(IntPtr executable, IntPtr graph);

    /// <summary>
    /// Changes whenever a step recorded now would record other work than one recorded before (a choice the device re-times
    /// in the real step moved to another lane, or was decided): a graph recorded at another epoch is stale
    /// (ComputeGraph.Stale), and a caller that replays steps in chunks records it again. Default: 0, never changing.
    /// </summary>
    long RecordingEpoch => 0;
}

/// <summary>
/// A device that records steps (<see cref="IGraphCaptureBackend"/>) and may run them live instead, as its choice of the
/// moment (Vulkan's graph form, decided in the real decoding step): while it does, its
/// <see cref="IGraphCaptureBackend.CaptureEnabled"/> is false, so ComputeGraph refuses a recording (the step run as it is
/// at every replay, stale once <see cref="IGraphCaptureBackend.RecordingEpoch"/> moves), and a decoding context hands the
/// device a chunk of such steps (<see cref="RunLiveSteps"/>), so the device can time them as it times a recorded step's
/// chunks.
/// </summary>
internal interface ILiveSteps
{
    /// <summary>
    /// The decoding step recorded next is of <paramref name="layers"/> layers' caches (DecodingContext.CaptureStep, before
    /// it records; 0 after): the device's choice of how such a step runs is its shape's. A recording made otherwise is no
    /// decoding step's.
    /// </summary>
    void DecodingStep(int layers);

    /// <summary>
    /// Runs <paramref name="times"/> steps of a refused recording of a decoding step of <paramref name="layers"/> layers'
    /// caches in turn, <paramref name="step"/> each (DecodingContext.ReplaySteps): timed where the device re-times a choice
    /// of the step in its chunks.
    /// </summary>
    void RunLiveSteps(int times, int layers, Action step);
}

/// <summary>Timing every kernel a device runs (<c>Idrak.Diagnostics.GpuProfiler</c>).</summary>
public interface IKernelProfiler
{
    /// <summary>Starts timing every kernel.</summary>
    void StartProfile();

    /// <summary>Stops timing; the kernels timed, each once in the order it first ran, with their calls, time (stopwatch ticks) and floating-point operations.</summary>
    IReadOnlyList<KernelProfile> StopProfile();
}

/// <summary>One kernel's times in a profile (<see cref="IKernelProfiler.StopProfile"/>): its calls, their time in stopwatch ticks and their floating-point operations.</summary>
public readonly record struct KernelProfile(string Name, long Calls, long Ticks, double Flops);

/// <summary>
/// Attention for rows of different lengths decoded together, each row from its own start (<see cref="Backend.AttentionRows"/>),
/// run by the device's own kernels. A device without it says what the segmented attention says
/// (<see cref="Backend.SupportsSegmentedAttention"/>).
/// </summary>
public interface IRowAttentionBackend
{
    /// <summary>
    /// Whether <see cref="TryAttentionRows"/> runs on this device for head size <paramref name="dim"/> and
    /// <paramref name="variant"/>, so callers batch such rows instead of running
    /// them apart.
    /// </summary>
    bool SupportsRows(int dim, AttentionVariant variant);

    /// <inheritdoc cref="Backend.AttentionRowsKernel"/>
    bool TryAttentionRows(Storage q, Storage keys, Storage values, Storage position, Storage y, Storage starts, int heads, int headsPerRow, int rowsPerHead,
        int steps, int capacity, int dim, float scale, AttentionVariant variant);
}

/// <summary>
/// Keys and values cached as rows of an element type (the stored cache formats, <c>KeyValueLayouts.Stored</c>: a row of
/// int8 codes with its float32 scale, bfloat16, float16), written and attended over by the device's own kernels, which
/// read each row as the type stores it (a value widened only in a register, where a product takes it; never a wider copy
/// of the cache). A device with none attends over such a cache with the kernels that read a typed input through its
/// type (the CPU's), or holds none (<see cref="Backend.StoredKeyValueRefusal"/>).
/// </summary>
public interface IStoredKeyValueBackend
{
    /// <summary>
    /// Why the device's kernels would not hold one cache tensor of <paramref name="bytes"/> bytes of rows of
    /// <paramref name="row"/> (an element type's row of <paramref name="dim"/> values), or null where they would: the type's
    /// rows they read, the head size they take, the shared memory and the storage they bind.
    /// </summary>
    string? WhyNoStoredKeyValues(IElementType row, int dim, long bytes);

    /// <summary>
    /// Rounds keys and values [heads, steps, dim] (float32) into the caches of rows of <paramref name="row"/> ([heads,
    /// capacity] rows) at slots position[0] + s (slots past the capacity are not written), each row once as
    /// <c>KeyValueLayouts.RoundRows</c> rounds it, bit for bit.
    /// </summary>
    void KeyValueWriteStored(IElementType row, Storage keys, Storage values, Storage cacheKeys, Storage cacheValues, Storage position, int heads, int steps,
        int capacity, int dim);

    /// <summary>
    /// Attention of q [heads, rows, dim] over caches of rows of <paramref name="row"/> ([kvHeads, capacity] rows, query head
    /// h reading cache row h / (heads / kvHeads)) as stored, each query row over its own range of slots: the tables
    /// <paramref name="starts"/>, <paramref name="ends"/> where given, else causal from <paramref name="position"/>[0]
    /// within the variant's window; the scores scaled, soft-capped, plus the bias where given; as
    /// <see cref="IHalfKeyValueBackend.AttentionSpansHalf"/> over a float16 cache. What every attention over such a cache
    /// runs: decoding, a prompt, the composed paths and image spans.
    /// </summary>
    void AttentionSpansStored(IElementType row, Storage q, Storage keys, Storage values, Storage? starts, Storage? ends, Storage? position, Storage? bias,
        Storage y, int heads, int kvHeads, int headsPerTable, int rows, int steps, int capacity, int dim, int biasRows, int biasColumns, float scale,
        AttentionVariant variant);

    /// <summary>
    /// <see cref="Backend.AttentionDecode"/> over caches of rows of <paramref name="row"/> (keys and values [heads, capacity]
    /// rows) through the device's decoding lane: the positions split over blocks, each split's rows read as stored, the
    /// splits combined; false where the device has no such lane for the rows, head size or variant (the caller then attends
    /// through <see cref="AttentionSpansStored"/>).
    /// </summary>
    bool AttentionDecodeStored(IElementType row, Storage q, Storage keys, Storage values, Storage position, Storage y, int heads, int rowsPerHead, int steps,
        int capacity, int dim, float scale, AttentionVariant variant);

    /// <summary>
    /// A prompt's attention (q [heads, rowsPerHead, dim], each row causal from <paramref name="position"/>[0] as
    /// <see cref="Backend.AttentionTiled"/>'s, within the variant's window) over caches of rows of <paramref name="row"/>
    /// ([heads, capacity] rows) through the device's tiled prompt path; false where the device has none for the rows, head
    /// size or variant (the default: the caller then attends through <see cref="AttentionSpansStored"/>).
    /// </summary>
    bool AttentionTiledStored(IElementType row, Storage q, Storage keys, Storage values, Storage position, Storage y, int heads, int rowsPerHead, int steps,
        int capacity, int dim, float scale, AttentionVariant variant) => false;
}

/// <summary>
/// Keys and values cached as 16-bit floats (the float16 cache format: each value rounded once to float16 as it is
/// written, two to a four-byte element of the cache's rows), written and attended over by the device's own kernels, which
/// read the cache as stored (each value widened only in a register, where a product takes it; never a wider copy of the
/// cache). A device without it holds no such cache.
/// </summary>
public interface IHalfKeyValueBackend
{
    /// <summary>
    /// Whether the device holds a float16 cache of head size <paramref name="dim"/>: its writes and every attention below
    /// for that head size alike.
    /// </summary>
    bool HoldsHalfKeyValues(int dim);

    /// <summary>
    /// Why the device would not hold one float16 cache tensor of <paramref name="words"/> four-byte elements for head size
    /// <paramref name="dim"/> (no kernels for the head size, a storage larger than its kernels bind), or null where it
    /// would. Asked when a cache's format is chosen (<see cref="Generation.KeyValueLayouts.ChosenAt"/>), so a cache
    /// the device cannot attend over is never made. No default: each device says what its own kernels take and any
    /// limit they have.
    /// </summary>
    string? WhyNoHalfKeyValues(int dim, long words);

    /// <summary>
    /// Rounds keys and values [heads, steps, dim] (float32) to float16 into the caches [heads, capacity, dim / 2 elements]
    /// at slots position[0] + s (slots past the capacity are not written).
    /// </summary>
    void KeyValueWriteHalf(Storage keys, Storage values, Storage cacheKeys, Storage cacheValues, Storage position, int heads, int steps, int capacity, int dim);

    /// <summary>
    /// Attention of q [heads, rows, dim] over float16 caches (keys and values [kvHeads, capacity, dim / 2 elements], query
    /// head h reading cache row h / (heads / kvHeads)) as stored, each query row over its own range of slots: from the
    /// tables <paramref name="starts"/>, <paramref name="ends"/> ([tables · rows] integers as floats, head h reading table
    /// h / <paramref name="headsPerTable"/>, as <see cref="Backend.AttentionSpans"/>) where given, else causal from
    /// <paramref name="position"/>[0]: row i's last slot min(position + i % <paramref name="steps"/>, capacity − 1), its
    /// first that one's window back (<see cref="AttentionVariant.Window"/>; 0: from slot 0). The scores scaled, soft-capped
    /// by the variant, plus <paramref name="bias"/>[((h · rows + i) mod biasRows) · biasColumns + slot] where a bias is
    /// given; a row whose range is empty gets zeros. What the composed paths attend with: image spans, a position bias,
    /// windows and caps outside the decoding kernels, the multi-head attention layer, every head size the device holds.
    /// </summary>
    void AttentionSpansHalf(Storage q, Storage keys, Storage values, Storage? starts, Storage? ends, Storage? position, Storage? bias, Storage y, int heads,
        int kvHeads, int headsPerTable, int rows, int steps, int capacity, int dim, int biasRows, int biasColumns, float scale, AttentionVariant variant);

    /// <summary><see cref="Backend.AttentionDecode"/> over float16 caches (keys and values [heads, capacity, dim / 2 elements]), every head size the device holds.</summary>
    void AttentionDecodeHalf(Storage q, Storage keys, Storage values, Storage position, Storage y, int heads, int rowsPerHead, int steps, int capacity,
        int dim, float scale, AttentionVariant variant);

    /// <summary>
    /// <see cref="Backend.AttentionTiled"/> (inference, head-major output) over float16 caches; false where the device has
    /// no such pass for this head size and variant (the caller then attends with <see cref="AttentionDecodeHalf"/>, which
    /// takes any rows).
    /// </summary>
    bool AttentionTiledHalf(Storage q, Storage keys, Storage values, Storage position, Storage y, int heads, int rowsPerHead, int steps, int capacity,
        int dim, float scale, AttentionVariant variant);
}

/// <summary>
/// Causal attention over packed sequences and its gradient (<see cref="Backend.AttentionSegmented"/>,
/// <see cref="Backend.AttentionSegmentedBackward"/>), run by the device's own kernels. A device without it has no such pass.
/// </summary>
public interface ISegmentedAttentionBackend
{
    /// <summary>
    /// Whether <see cref="TryAttentionSegmented"/> and its gradient run on this device for head size <paramref name="dim"/>
    /// and <paramref name="variant"/>.
    /// </summary>
    bool SupportsSegmented(int dim, AttentionVariant variant);

    /// <inheritdoc cref="Backend.AttentionSegmentedKernel"/>
    bool TryAttentionSegmented(Storage q, Storage keys, Storage values, Storage y, Storage? logSumExp, Storage starts, Storage ends, int heads,
        int headsPerRow, int rowsPerHead, int steps, int dim, float scale, AttentionVariant variant);

    /// <inheritdoc cref="Backend.AttentionSegmentedBackwardKernel"/>
    bool TryAttentionSegmentedBackward(Storage q, Storage keys, Storage values, Storage output, Storage logSumExp, Storage dOutput, Storage dq, Storage dkeys,
        Storage dvalues, Storage starts, Storage ends, int heads, int headsPerRow, int rowsPerHead, int steps, int dim, float scale, AttentionVariant variant);
}

/// <summary>
/// The recurrent layers' kernels (<see cref="Backend.LstmCell"/> and the rest): one time step of a cell, a step with its
/// recurrent product inside, and a whole sequence in one call, with their gradients. A kernel returns false for sizes it
/// has no pass for; without the interface every step is composed from products and element-wise operations.
/// </summary>
public interface IRecurrentKernels
{
    /// <inheritdoc cref="Backend.LstmCellKernel"/>
    bool TryLstmCell(Storage projected, Storage recurrent, Storage cell, Storage hidden, Storage output, Storage? gates, Storage? cells, int step, int steps,
        int batch, int hiddenSize);

    /// <inheritdoc cref="Backend.LstmCellBackwardKernel"/>
    bool TryLstmCellBackward(Storage gates, Storage cells, Storage? dOutput, Storage dHidden, Storage dCell, Storage dGates, Storage dStep, int step,
        int previous, int steps, int batch, int hiddenSize);

    /// <inheritdoc cref="Backend.GruCellKernel"/>
    bool TryGruCell(Storage projected, Storage recurrent, Storage? hiddenBias, Storage hidden, Storage output, Storage? gates, int step, int steps, int batch,
        int hiddenSize);

    /// <inheritdoc cref="Backend.GruCellBackwardKernel"/>
    bool TryGruCellBackward(Storage gates, Storage output, Storage? dOutput, Storage dHidden, Storage dGates, Storage dRecurrent, Storage dStep, int step,
        int previous, int steps, int batch, int hiddenSize);

    /// <inheritdoc cref="Backend.LstmStepKernel"/>
    bool TryLstmStep(Storage projected, Storage weights, Storage cell, Storage output, Storage? gates, Storage? cells, int step, int previous, int steps,
        int batch, int hiddenSize);

    /// <inheritdoc cref="Backend.LstmStepBackwardKernel"/>
    bool TryLstmStepBackward(Storage gates, Storage cells, Storage? dOutput, Storage weightsT, Storage dCell, Storage dGates, int step, int next,
        int previous, int steps, int batch, int hiddenSize);

    /// <inheritdoc cref="Backend.GruStepKernel"/>
    bool TryGruStep(Storage projected, Storage weights, Storage? hiddenBias, Storage output, Storage? gates, int step, int previous, int steps, int batch,
        int hiddenSize);

    /// <inheritdoc cref="Backend.GruStepBackwardKernel"/>
    bool TryGruStepBackward(Storage gates, Storage output, Storage? dOutput, Storage weightsT, Storage dHidden, Storage dGates, Storage dRecurrent, int step,
        int next, int previous, int steps, int batch, int hiddenSize);

    /// <inheritdoc cref="Backend.LstmSequenceKernel"/>
    bool TryLstmSequence(Storage projected, Storage weights, Storage cell, Storage output, Storage? gates, Storage? cells, int steps, int batch,
        int hiddenSize, bool reverse);

    /// <inheritdoc cref="Backend.LstmSequenceBackwardKernel"/>
    bool TryLstmSequenceBackward(Storage gates, Storage cells, Storage? dOutput, Storage weightsT, Storage dCell, Storage dGates, int steps, int batch,
        int hiddenSize, bool reverse);

    /// <inheritdoc cref="Backend.GruSequenceKernel"/>
    bool TryGruSequence(Storage projected, Storage weights, Storage? hiddenBias, Storage output, Storage? gates, int steps, int batch, int hiddenSize,
        bool reverse);

    /// <inheritdoc cref="Backend.GruSequenceBackwardKernel"/>
    bool TryGruSequenceBackward(Storage gates, Storage output, Storage? dOutput, Storage weightsT, Storage dHidden, Storage dGates, Storage dRecurrent,
        int steps, int batch, int hiddenSize, bool reverse);
}

/// <summary>
/// Keeping tensors in system memory when the device is full (<see cref="Backend.Offload"/>). A device that implements it
/// moves live storages between memories, so <see cref="Backend"/> runs every operation of it inside an operation scope
/// from the start (a move waits until no other thread is inside one); a device without it pays nothing for that.
/// </summary>
public interface IOffloadingBackend
{
    /// <summary>The device's offloading (<see cref="IMemoryOffload"/>).</summary>
    IMemoryOffload MemoryOffload { get; }
}

/// <summary>
/// Copies from this device straight into another device's memory (<see cref="Backend.CopyTo"/>): another backend of the
/// same device, a peer device. A device without it copies inside itself, and to any other device through host memory.
/// </summary>
public interface IPeerCopyBackend
{
    /// <summary>
    /// Whether <see cref="CopyToPeer"/> reaches <paramref name="destination"/>'s memory (a backend other than this one) without
    /// a trip through host memory.
    /// </summary>
    bool ReachesDirectly(Backend destination);

    /// <summary>
    /// Copies the first <paramref name="count"/> values (more than 0) of <paramref name="source"/>, on this backend, into
    /// <paramref name="destination"/>, on another backend <see cref="ReachesDirectly"/> reaches; <see cref="Backend.CopyTo"/>
    /// calls it with the arguments checked. The copy has finished when the call returns.
    /// </summary>
    void CopyToPeer(Storage source, Storage destination, int count);
}

/// <summary>
/// A backend whose own kernels can be unavailable as a whole (compiled at run time by a compiler that may be missing, refused
/// by the driver, turned off by a setting): why, or null while they run. Every operation then takes the host fallback (each
/// call copying its operands to the CPU and back), and device listings, diagnostics and <see cref="Diagnostics.HostFallback"/>
/// name the reason.
/// </summary>
public interface IKernelAvailability
{
    /// <summary>Why the backend's kernels are unavailable (loading them first when they were not tried yet), or null when they run.</summary>
    string? KernelsUnavailable();
}

/// <summary>What a device reports about its memory beyond <see cref="Backend.GetMemoryUsage"/> (<see cref="Backend.AvailableMemory"/>, <see cref="Backend.FreeMemory"/>).</summary>
public interface IMemoryReport
{
    /// <summary>
    /// Bytes of device memory new tensors can take now, as the device reports it (its free memory and the blocks its pool
    /// keeps for reuse, within <see cref="ComputeResources.GpuMemoryLimit"/>), or null when the device cannot tell now.
    /// </summary>
    long? ReportAvailableMemory();

    /// <summary>
    /// Bytes of device memory the device's driver reports free now (outside every pool, before any reserve), or null when
    /// the driver reports none.
    /// </summary>
    long? ReportFreeMemory();

    /// <summary>
    /// Bytes of device memory the device keeps free (its reserve: <see cref="ReportAvailableMemory"/> leaves them out), or
    /// null when it keeps none it can tell.
    /// </summary>
    long? ReportReserve() => null;

    /// <summary>
    /// Whether pinning system memory lowers the free memory the device's driver reports (a device that shares its memory
    /// with the host), as the device measured it (the driver's free figure before and after a pinned block of its own),
    /// or null while it has not measured it. Default: null.
    /// </summary>
    bool? ReportPinnedMemoryInFree() => null;
}

/// <summary>
/// Timing work by the device's own clock (a model step's products as its proof times them, <see cref="DeviceProof"/>, and
/// the default device's head to head, <see cref="DeviceProof.Fastest"/>): the time the device's work queue takes over runs
/// of work queued back to back, read from marks the device records on the queue (CUDA's and HIP's events, Vulkan's
/// timestamps), not from the host's clock, which also counts the host's launches and its waits; and the bytes its last
/// cache holds, which a timed weight passes so it is read from the device's memory as a model step reads its layers. A
/// device without it is timed from the host.
/// </summary>
public interface IDeviceTiming
{
    /// <summary>
    /// The device's time in ms of <paramref name="runs"/> runs of <paramref name="run"/> (each queuing the device's work),
    /// queued back to back between two marks on the device's work queue, the first after the work queued before it; waits
    /// for the second. Null where the device keeps no such marks now (Vulkan without timestamps, or with them hidden): the
    /// caller times the runs from the host.
    /// </summary>
    double? TimeQueued(Action run, int runs);

    /// <summary>The bytes the device's last cache (its L2) holds, as the device reports or measures it; 0 where unknown.</summary>
    long LastCacheBytes { get; }
}

/// <summary>A device that places long-lived allocations (weights, attention caches) together (<see cref="Backend.LongLivedAllocations"/>).</summary>
public interface ILongLivedAllocations
{
    /// <summary>
    /// Until the result is disposed, this thread's allocations on the device are long-lived: the device may place them
    /// together (CUDA: blocks the driver would round up to its page are taken from shared chunks,
    /// <see cref="ComputeResources.GpuChunkBytes"/>, so the rounding is paid once a chunk). Scopes nest.
    /// </summary>
    IDisposable BeginLongLivedAllocations();

    /// <summary>
    /// Until the result is disposed, this thread's allocations on the device are long-lived blocks of a few sizes made and
    /// freed over and over (an expert cache's experts): the device may place each in a slot of its size (CUDA: slabs of
    /// one size class carved from chunks, a slot taken and given back in constant time, apart from the shared chunks).
    /// By default the long-lived scope (<see cref="BeginLongLivedAllocations"/>). Scopes nest.
    /// </summary>
    IDisposable BeginSlabAllocations() => BeginLongLivedAllocations();
}
