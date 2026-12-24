// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Diagnostics;

namespace Idrak.Abstraction;

/// <summary>
/// A recorded sequence of device work that can be replayed with a single launch. On CUDA this is a CUDA Graph:
/// the ~hundreds of small kernel launches of, say, one transformer decoding step become one
/// <c>cuGraphLaunch</c>, removing nearly all CPU launch overhead. On the CPU (or if recording fails) replaying
/// simply runs the step again, so code using graphs works everywhere.
/// </summary>
/// <remarks>
/// A recorded step must be replayable as-is: kernel arguments (sizes, offsets, scalars) are frozen at recording
/// time, so anything that changes between replays must live in device memory (e.g. a position counter updated by
/// the step itself). The step must not copy data from the host or read results back while recording, and the
/// tensors it uses (weights, caches, input and output buffers) must stay alive and on the same device.
/// </remarks>
public sealed class ComputeGraph : IDisposable
{
    private readonly Device _device;
    private readonly IGraphCaptureBackend? _graphs;                   // the device's recording, when the step was recorded
    private readonly Action? _fallback;
    private readonly IntPtr _executable;
    private readonly IntPtr _graph;
    private readonly List<Tensor> _tensors;
    private readonly List<Storage> _owned;
    private bool _disposed;

    // The device's recording epoch the step was recorded at (IGraphCaptureBackend.RecordingEpoch), or, for a step a device
    // that records refused to record now (its CaptureEnabled false), the epoch at the refusal and that device.
    private long _epoch;
    private IGraphCaptureBackend? _refusedBy;

    // A decoding step's recording (DecodingContext.CaptureStep): the context it was recorded on (its number, 0 for none)
    // and the growths of that context's caches at the time (a step recorded before a growth reads freed caches).
    internal long RecordedContext;
    internal int RecordedGrowths;

    private ComputeGraph(Device device, Action? fallback, IntPtr executable, IntPtr graph, List<Tensor> tensors, List<Storage> owned, string? failure)
    {
        _device = device;
        _graphs = executable != IntPtr.Zero ? (IGraphCaptureBackend)device.Backend : null;
        _fallback = fallback;
        _executable = executable;
        _graph = graph;
        _tensors = tensors;
        _owned = owned;
        FailureReason = failure;
    }

    [ThreadStatic]
    private static int t_capturing;

    // Open RunStepsDirectly scopes (any thread).
    private static int s_direct;

    /// <summary>
    /// Until the returned scope is disposed, graphs recorded on any thread replay by running their steps, as on a device
    /// without graphs: every kernel launches on its own, so a profiler (the "kernels" probe, <c>GpuProfiler</c>) times
    /// each one, decoding steps included. Slower; for profiling and diagnostics. Graphs recorded before keep replaying.
    /// </summary>
    public static IDisposable RunStepsDirectly()
    {
        Interlocked.Increment(ref s_direct);
        return new DirectScope();
    }

    private sealed class DirectScope : IDisposable
    {
        private int _ended;

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _ended, 1) == 0)
            {
                Interlocked.Decrement(ref s_direct);
            }
        }
    }

    /// <summary>Whether work on this thread is being recorded into a graph (its buffers must outlive the recording).</summary>
    public static bool IsCapturing => t_capturing > 0;

    /// <summary>True when replays use a real device graph; false when they re-run the step (CPU, or recording failed).</summary>
    public bool IsRecorded => _executable != IntPtr.Zero;

    /// <summary>
    /// Whether the device would record other work for this step now than it recorded (a choice it re-times in the real step
    /// moved on: IGraphCaptureBackend.RecordingEpoch): a caller that replays the step in chunks records it again before the
    /// next. A step a device that records refused to record for now (a choice it re-times in the steps themselves, so they
    /// run as they are) is stale once that epoch moves too, so the caller records it once the device allows it (the choice
    /// decided) instead of running it as it is to the end. False for a step not recorded otherwise.
    /// </summary>
    public bool Stale => (_graphs ?? _refusedBy) is { } graphs && !_disposed && graphs.RecordingEpoch != _epoch;

    /// <summary>The device that refused to record this step for now (it runs as it is at every replay), or null.</summary>
    internal IGraphCaptureBackend? RefusedBy => _refusedBy;

    /// <summary>Why recording was not possible, when <see cref="IsRecorded"/> is false on a device that supports graphs.</summary>
    public string? FailureReason { get; }

    /// <summary>
    /// Records <paramref name="step"/> on <paramref name="device"/>. The step is executed once as part of recording
    /// only on devices without graph support; on CUDA, recording does not run it (call <see cref="Replay()"/>).
    /// </summary>
    public static ComputeGraph Capture(Device device, Action step) => Capture(device, step, "a step");

    /// <summary>
    /// Records <paramref name="step"/> on <paramref name="device"/>, as <see cref="Capture(Device, Action)"/>;
    /// <paramref name="work"/> names it ("a decoding step") where a failed recording is reported
    /// (<see cref="GraphRecordingFailed"/>, with <see cref="FailureReason"/>).
    /// </summary>
    public static ComputeGraph Capture(Device device, Action step, string work)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(work);
        var backend = device.Backend;
        if (Volatile.Read(ref s_direct) > 0)
        {
            return new ComputeGraph(device, step, IntPtr.Zero, IntPtr.Zero, [], [], null);
        }

        if (!backend.SupportsGraphs)
        {
            return backend is IGraphCaptureBackend refusing ? Refused(device, step, refusing) : new ComputeGraph(device, step, IntPtr.Zero, IntPtr.Zero, [], [], null);
        }

        var graphs = (IGraphCaptureBackend)backend;                       // SupportsGraphs: the device records
        long epoch = graphs.RecordingEpoch;
        long started = Telemetry.StartStage();
        var scope = new TensorScope();
        graphs.BeginCapture();
        try
        {
            using (Autograd.NoGrad())
            {
                t_capturing++;
                try
                {
                    step();
                }
                finally
                {
                    t_capturing--;
                }
            }

            var (executable, graph, owned) = graphs.EndCapture();
            var kept = scope.Detach();
            if (started != 0)
            {
                long bytes = 0;
                owned.ForEach(s => bytes += 4L * s.Length);
                kept.ForEach(t => bytes += 4L * t.Size);
                Telemetry.InferenceStage(InferenceStageKind.GraphCapture, device, started, 1, bytes);
            }

            return new ComputeGraph(device, null, executable, graph, kept, owned, null) { _epoch = epoch };
        }
        catch (Exception ex)
        {
            foreach (var storage in graphs.AbortCapture())
            {
                storage.Release();
            }

            scope.Dispose();
            Telemetry.GraphRecordingFailed(new GraphRecordingFailed(backend.Kind, work, ex.Message));
            return new ComputeGraph(device, step, IntPtr.Zero, IntPtr.Zero, [], [], ex.Message);
        }
    }

    /// <summary>
    /// <paramref name="step"/> run as it is at every replay, <paramref name="device"/>'s recording (<paramref name="epochs"/>)
    /// refused for now: stale once its epoch moves (<see cref="Stale"/>). Tests make one over a played device.
    /// </summary>
    internal static ComputeGraph Refused(Device device, Action step, IGraphCaptureBackend epochs) =>
        new(device, step, IntPtr.Zero, IntPtr.Zero, [], [], null) { _refusedBy = epochs, _epoch = epochs.RecordingEpoch };

    /// <summary>Runs the recorded work again (asynchronously on the device).</summary>
    public void Replay()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_graphs is { } graphs)
        {
            graphs.ReplayGraph(_executable);
            return;
        }

        using var scope = new TensorScope();
        using (Autograd.NoGrad())
        {
            _fallback!();
        }
    }

    /// <summary>
    /// Runs the recorded work <paramref name="times"/> times in turn (asynchronously on the device): on a device that runs a
    /// loop of a recorded graph by itself, its measured choice of a launch each time or one launch of the loop
    /// (<see cref="IGraphCaptureBackend.ReplayGraph(IntPtr, IntPtr, int, ref object?)"/>), the same work either way; else
    /// <see cref="Replay()"/> as many times.
    /// </summary>
    public void Replay(int times)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(times);
        if (_graphs is { } graphs)
        {
            graphs.ReplayGraph(_executable, _graph, times, ref _loop);
            return;
        }

        for (int i = 0; i < times; i++)
        {
            Replay();
        }
    }

    // What the device keeps for the graph's loop between replays (Replay(int)), or null.
    private object? _loop;

    /// <summary>Destroys the graph and returns its memory to the device pool.</summary>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        if (_graphs is { } graphs)
        {
            _device.Backend.Synchronize();
            if (_loop is { } loop)
            {
                graphs.DestroyLoop(loop);
            }

            graphs.DestroyGraph(_executable, _graph);
        }

        _tensors.ForEach(t => t.Dispose());
        _owned.ForEach(s => s.Release());
    }
}
