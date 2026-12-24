// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using static Idrak.Gpu.Hip.HipRuntime;

namespace Idrak.Gpu.Hip;

// Recording work as a graph and replaying it on HIP (IGraphCaptureBackend, ComputeGraph: a decoding step recorded once and
// replayed at every position, its positions and masks read on the device), as CUDA's (CudaBackend.Decoding.cs): the stream
// captured in relaxed mode between BeginCapture and EndCapture, the graph instantiated (and uploaded where the runtime can)
// and replayed by hipGraphLaunch. No loop of a graph in one launch (CUDA's conditional nodes): steps replay a launch each.
// - Kernel arguments: while a graph records, each launch's argument bytes, their size and hipModuleLaunchKernel's `extra`
//   array are copied into pinned memory the graph keeps until it is destroyed (RecordingExtra), so the graph is right
//   whether the runtime copies them at capture or reads them at a replay (an eager launch's are copied as it is queued);
//   every launch goes through it (HipBackend.Profile.cs's Launch: the GCN kernels' and the plug-ins').
// - Memory: a block the recording thread frees while it records is the graph's: taken again only by the recording, then
//   owned by the graph (EndCapture's Owned), never handed to other work while the graph lives; nothing goes back to the
//   runtime and no cache is given back while it records.
// - The stream gate (HipStreamGate, one a device, as CUDA's StreamGates): every launch, copy, fill, event and wait on a
//   stream holds it for reading (UseStream), and a recording holds it for writing from BeginCapture to its end, so no other
//   thread's work enters a recording and two recordings on one device never overlap; the recording thread's own work goes
//   through. A replay holds it for writing while its launch is queued (no other thread's work among the graph's, as CUDA's
//   one launch of a graph keeps it), and a copy between device memory and pageable host memory holds the device's host
//   copy lock with its wait (one such copy at a time: HipStreamGate).
// - Host syncs: on the recording thread, a wait for the stream or a copy from or to the host (a download, an upload, a
//   synchronize, a host fallback's copies, a staged copy) is refused with what it was (RefuseRecording), so the recording
//   fails and its step runs as it is (ComputeGraph reports why).
// - Measured choices: nothing is measured while a graph records (CanMeasure, HipBackend.Tuning.cs), and a tie the pass
//   re-times runs the lane it stands for; RecordingEpoch moves whenever a choice is measured, decided or taken
//   (HipTuningTable.Changes), so a step recorded before it is recorded again.
// - Off: IDRAK_HIP_GRAPHS=0 (or false, off, no), a profile (it times every launch alone), GCN kernels unavailable, a runtime
//   without the graph calls, or one that fails to record and instantiate an empty stream once (the probe); GraphsRefusal
//   says which.
internal sealed unsafe partial class HipBackend : IGraphCaptureBackend
{
    /// <summary>The setting that turns graph recording off on HIP (0, false, off or no); unset, steps are recorded where the runtime can.</summary>
    internal const string GraphsVariable = "IDRAK_HIP_GRAPHS";

    /// <summary>Whether <c>IDRAK_HIP_GRAPHS</c> turns recording off (tests set it).</summary>
    internal static bool GraphsOff { get; set; } = Idrak.Abstraction.Devices.TuningFiles.IsOff(Environment.GetEnvironmentVariable(GraphsVariable));

    // The thread recording a graph (0: none); the blocks it freed while recording (the graph's), the argument blocks its
    // launches keep, and its operation scope (the move guard, from BeginCapture to its end). The blocks under the pool lock.
    private int _recordingThread;
    private List<HipDeviceBlock>? _captureFree;
    private List<byte[]>? _recordingArguments;
    private OperationScope _recording;
    private bool _recordingScoped;

    // The device's stream gate (HipStreamGate.Of its runtime ordinal: every backend of the device shares it), made at its first use.
    private HipStreamGate? _streamGate;

    private HipStreamGate StreamGate => _streamGate ??= HipStreamGate.Of(_device.RuntimeOrdinal);

    // Holds the stream gate for reading while work is queued on the stream (until disposed).
    internal HipStreamGate.Reading UseStream() => StreamGate.Use();

    // The graphs recorded and not yet destroyed (the dispose destroys what their owners left).
    private readonly List<HipGraphRecord> _graphs = [];

    // The probe's answer (null: not run yet; "" recorded; else why not), under _graphsProbeLock.
    private string? _graphsProbe;
    private readonly Lock _graphsProbeLock = new();

    // A recorded graph: its executable, its graph, the argument blocks its launches read.
    private sealed record HipGraphRecord(IntPtr Executable, IntPtr Graph, List<byte[]> Arguments);

    /// <summary>The graphs recorded and not yet destroyed (tests).</summary>
    internal int LiveGraphs
    {
        get
        {
            lock (_graphs)
            {
                return _graphs.Count;
            }
        }
    }

    /// <summary>Why this backend records no graphs, or null where it does.</summary>
    internal string? GraphsRefusal()
    {
        if (GraphsOff)
        {
            return $"turned off by {GraphsVariable}";
        }

        if (hipStreamBeginCapture == null || hipStreamEndCapture == null || hipGraphInstantiate == null || hipGraphLaunch == null || hipGraphExecDestroy == null
            || hipGraphDestroy == null)
        {
            return "the HIP runtime has no graph calls (hipStreamBeginCapture, hipStreamEndCapture, hipGraphInstantiate, hipGraphLaunch, hipGraphExecDestroy, hipGraphDestroy)";
        }

        if (_profile is not null)
        {
            return "a profile times every launch alone";
        }

        if (KernelSet is null)
        {
            return $"its GCN kernels are unavailable ({KernelsUnavailableReason})";
        }

        return GraphsProbe() is { Length: > 0 } failed ? failed : null;
    }

    // Records an empty stream once, instantiates and destroys it: "" where that works, else why not (a runtime whose graph
    // calls exist but fail never records a step).
    private string GraphsProbe()
    {
        if (Volatile.Read(ref _graphsProbe) is { } known)
        {
            return known;
        }

        lock (_graphsProbeLock)
        {
            if (_graphsProbe is { } settled)
            {
                return settled;
            }

            StreamGate.BeginRecording();                                         // no other work enters the probe's recording
            MakeCurrent();
            string answer = "";
            IntPtr graph = IntPtr.Zero, executable = IntPtr.Zero;
            int result = hipStreamBeginCapture(_stream, StreamCaptureModeRelaxed);
            if (result != Success)
            {
                answer = $"hipStreamBeginCapture failed: {Describe(result)}";
            }
            else if ((result = hipStreamEndCapture(_stream, &graph)) != Success)
            {
                answer = $"hipStreamEndCapture failed: {Describe(result)}";
            }
            else if ((result = hipGraphInstantiate(&executable, graph, null, null, 0)) != Success)
            {
                answer = $"hipGraphInstantiate failed: {Describe(result)}";
            }

            if (executable != IntPtr.Zero)
            {
                hipGraphExecDestroy(executable);
            }

            if (graph != IntPtr.Zero)
            {
                hipGraphDestroy(graph);
            }

            StreamGate.EndRecording();
            Volatile.Write(ref _graphsProbe, answer);
            return answer;
        }
    }

    // No graph either while a decoding step's tie is re-timed in the steps (a step-sized product's segment set, TieRetime.Step,
    // undecided and used): a recording runs the lane the set stands for and its replays ask no choice, so the set would take
    // no use; the steps run as they are until it is decided (the decoding loop's next generation records again).
    bool IGraphCaptureBackend.CaptureEnabled => GraphsRefusal() is null && !(Autotune && Tuning.Retimes.PendingAt(Volatile.Read(ref _launches), steps: true));

    long IGraphCaptureBackend.RecordingEpoch => Tuning.Changes;

    void IGraphCaptureBackend.BeginCapture()
    {
        if (GraphsRefusal() is { } why)
        {
            throw new HipException($"{Name} records no graphs: {why}.");
        }

        var operation = EnterOperation();                                     // no move while it records; before the stream gate, as every operation
        try
        {
            if (RecordingHere)
            {
                throw new InvalidOperationException("A graph is already being recorded on this thread.");
            }

            StreamGate.BeginRecording();                                         // other threads' stream work and recordings wait for this one
            MakeCurrent();
            lock (_pool)
            {
                _captureFree = [];
                _recordingArguments = [];
                Volatile.Write(ref _recordingThread, Environment.CurrentManagedThreadId);
            }

            int result = hipStreamBeginCapture(_stream, StreamCaptureModeRelaxed);
            if (result != Success)
            {
                EndRecordingState();
                Check(result, nameof(hipStreamBeginCapture));
            }

            (_recording, _recordingScoped) = (operation, true);
        }
        catch
        {
            StreamGate.EndRecording();
            operation.Dispose();
            throw;
        }
    }

    (IntPtr Executable, IntPtr Graph, List<Storage> Owned) IGraphCaptureBackend.EndCapture()
    {
        MakeCurrent();
        try
        {
            IntPtr graph = IntPtr.Zero, executable = IntPtr.Zero;
            string call = nameof(hipStreamEndCapture);
            int result = hipStreamEndCapture(_stream, &graph);
            var owned = TakeCaptureBlocks();
            var arguments = TakeRecordingArguments();
            if (result == Success)
            {
                call = nameof(hipGraphInstantiate);
                result = hipGraphInstantiate(&executable, graph, null, null, 0);
            }

            if (result == Success && hipGraphUpload != null)
            {
                call = nameof(hipGraphUpload);
                result = hipGraphUpload(executable, _stream);                    // uploaded now rather than by its first launch
            }

            if (result != Success)
            {
                if (executable != IntPtr.Zero)
                {
                    hipGraphExecDestroy(executable);
                }

                if (graph != IntPtr.Zero)
                {
                    hipGraphDestroy(graph);
                }

                owned.ForEach(o => o.Release());                                 // recorded, never run: no work uses them
                Check(result, call);
            }

            var record = new HipGraphRecord(executable, graph, arguments);
            lock (_graphs)
            {
                _graphs.Add(record);                                             // destroyed by the dispose if its owner has not
            }

            return (executable, GCHandle.ToIntPtr(GCHandle.Alloc(record)), owned);   // the graph's slot: a handle to its record
        }
        finally
        {
            EndRecording();
        }
    }

    List<Storage> IGraphCaptureBackend.AbortCapture()
    {
        MakeCurrent();
        try
        {
            IntPtr graph = IntPtr.Zero;
            if (Volatile.Read(ref _recordingThread) != 0 && hipStreamEndCapture(_stream, &graph) == Success && graph != IntPtr.Zero)
            {
                hipGraphDestroy(graph);
            }

            TakeRecordingArguments();
            return TakeCaptureBlocks();
        }
        finally
        {
            EndRecording();
        }
    }

    void IGraphCaptureBackend.ReplayGraph(IntPtr executable)
    {
        using var hold = StreamGate.Exclusive();                           // the graph's work enters the stream together (HipStreamGate)
        MakeCurrent();
        Volatile.Write(ref _lastLaunchMs, Environment.TickCount64);        // the device's latest work (DeviceWarmDue)
        Check(hipGraphLaunch(executable, _stream), nameof(hipGraphLaunch));
    }

    void IGraphCaptureBackend.DestroyGraph(IntPtr executable, IntPtr graph)
    {
        var handle = GCHandle.FromIntPtr(graph);
        var record = (HipGraphRecord)handle.Target!;
        handle.Free();
        lock (_graphs)
        {
            if (!_graphs.Remove(record))
            {
                return;                                                          // the dispose destroyed it already
            }
        }

        MakeCurrent();
        hipGraphExecDestroy(record.Executable);
        hipGraphDestroy(record.Graph);
    }

    // Every graph still held (the dispose's: their owners outlived the backend).
    private void DestroyGraphs()
    {
        HipGraphRecord[] left;
        lock (_graphs)
        {
            left = [.. _graphs];
            _graphs.Clear();
        }

        foreach (var record in left)
        {
            if (hipGraphExecDestroy != null && hipGraphDestroy != null)
            {
                hipGraphExecDestroy(record.Executable);
                hipGraphDestroy(record.Graph);
            }
        }
    }

    // The recording's end: no thread records, the stream gate opens (waiting threads go on), the operation scope ends.
    private void EndRecording()
    {
        EndRecordingState();
        if (_recordingScoped)
        {
            var operation = _recording;
            (_recording, _recordingScoped) = (default, false);
            operation.Dispose();
        }
    }

    private void EndRecordingState()
    {
        lock (_pool)
        {
            Volatile.Write(ref _recordingThread, 0);
        }

        StreamGate.EndRecording();
    }

    // The blocks freed while recording, as storages the graph owns (counted in use again; released, they go to the pool).
    private List<Storage> TakeCaptureBlocks()
    {
        lock (_pool)
        {
            var owned = new List<Storage>();
            foreach (var block in _captureFree ?? [])
            {
                _memory.Reused(BlockBytes(block.Capacity));
                owned.Add(new HipStorage(this, block.Pointer, block.Capacity, block.Capacity) { Block = block });
            }

            _captureFree = null;
            return owned;
        }
    }

    private List<byte[]> TakeRecordingArguments()
    {
        lock (_pool)
        {
            var kept = _recordingArguments ?? [];
            _recordingArguments = null;
            return kept;
        }
    }

    // Whether this thread records a graph now.
    private bool RecordingHere => Volatile.Read(ref _recordingThread) is int thread && thread != 0 && thread == Environment.CurrentManagedThreadId;

    // Before a wait for the stream or a copy from or to the host (`what`): refused on the recording thread, so its
    // recording fails and the step runs as it is (another thread's waits at the stream gate).
    private void RefuseRecording(string what)
    {
        if (RecordingHere)
        {
            throw new HipException($"{Name} is recording a graph: {what} would wait for the stream or copy host memory, which a recording refuses");
        }
    }

    // A launch's `extra` array while a graph records (every launch's: GCN kernels' and plug-ins', HipBackend.Profile.cs,
    // the stream gate held): on the recording thread, its arguments (the buffer `extra` names, of the size it names) copied
    // into a block the graph keeps (ArgumentsBlock) and that block's array returned; elsewhere the same array.
    private void** RecordingExtra(void** extra)
    {
        if (!RecordingHere)
        {
            return extra;
        }

        if (extra == null)
        {
            return null;                                                         // no arguments to keep
        }

        if ((nint)extra[0] != LaunchParamBufferPointer || (nint)extra[2] != LaunchParamBufferSize || (nint)extra[4] != LaunchParamEnd)
        {
            throw new HipException($"{Name} is recording a graph: a launch's arguments are not in hipModuleLaunchKernel's buffer form, so it cannot keep them");
        }

        var block = ArgumentsBlock(new ReadOnlySpan<byte>(extra[1], checked((int)*(nuint*)extra[3])));
        lock (_pool)
        {
            _recordingArguments?.Add(block);
        }

        return (void**)Unsafe.AsPointer(ref MemoryMarshal.GetArrayDataReference(block));
    }

    // The bytes a recorded launch's arguments take in their block: hipModuleLaunchKernel's `extra` array (five pointers),
    // the arguments' size, then the arguments.
    internal const int ArgumentsHeaderBytes = 6 * sizeof(ulong);

    /// <summary>
    /// A pinned block holding a launch's arguments as hipModuleLaunchKernel's <c>extra</c> reads them, for a graph to keep:
    /// at 0 the extra array (the buffer-pointer marker, the arguments' address, the buffer-size marker, the size's address,
    /// the end marker), at 40 the size, from 48 the argument bytes. Pinned (the pinned heap), so its addresses stay put.
    /// </summary>
    internal static byte[] ArgumentsBlock(ReadOnlySpan<byte> arguments)
    {
        var block = GC.AllocateUninitializedArray<byte>(ArgumentsHeaderBytes + arguments.Length, pinned: true);
        byte* at = (byte*)Unsafe.AsPointer(ref MemoryMarshal.GetArrayDataReference(block));
        var extra = (ulong*)at;
        extra[0] = (ulong)LaunchParamBufferPointer;
        extra[1] = (ulong)(at + ArgumentsHeaderBytes);
        extra[2] = (ulong)LaunchParamBufferSize;
        extra[3] = (ulong)(at + 5 * sizeof(ulong));
        extra[4] = (ulong)LaunchParamEnd;
        *(ulong*)(at + 5 * sizeof(ulong)) = (ulong)arguments.Length;
        arguments.CopyTo(new Span<byte>(at + ArgumentsHeaderBytes, arguments.Length));
        return block;
    }
}
