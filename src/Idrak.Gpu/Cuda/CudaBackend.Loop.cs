// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using static Idrak.Gpu.Cuda.CudaDriver;

namespace Idrak.Gpu.Cuda;

// The token loop: a recorded decoding step replayed several times in turn (ComputeGraph.Replay(int)) by one launch of a
// graph whose WHILE node repeats it: the node's body is the step as a child graph, then token_loop_tick
// (PtxKernels.Loop.cs), which counts down a word the host sets before the launch and sets the node's condition by
// cudaGraphSetConditional, a function the driver's own JIT provides (Idrak's PTX through the driver; no device runtime
// library is linked). Against a launch a step, a measured choice per step graph (its nodes' count), timed on the decoding
// chunks themselves as they run (a chunk of at least TimedSteps steps each way, in the order A B B A, a step's time on
// the device between events), the same work either way: the two lanes timed head to head inside the real step, so the
// faster wins by any amount, whatever their launches (the owner's tie rule: lanes within the tie margin of each other are
// settled by that head to head, never by the established path or the fewer launches). Every chunk runs a launch a step,
// the formula's lane, while nothing is measured (IDRAK_AUTOTUNE=0, a chunk shorter than TimedSteps before the choice is
// settled). The loop's graph is made (instantiated and uploaded) only
// when a chunk is to run it or time it, so a step that keeps a launch a step pays nothing for it. Where the driver has no
// conditional nodes (CudaFeatures.GraphLoop: a CUDA 12.3 driver; IDRAK_CUDA_HIDE=loop, graphs or plain hide it) or
// refuses the loop's graph, each step is launched on its own.
internal sealed unsafe partial class CudaBackend
{
    /// <summary>Tests and benchmarks: the token loop's lane (0 a launch a step, 1 one launch of the loop) instead of the measured one.</summary>
    internal static int? ForcedTokenLoop { get; set; }

    /// <summary>Launches of a token loop on this device so far (tests: the loop ran).</summary>
    internal int TokenLoopLaunches => Volatile.Read(ref _tokenLoopLaunches);

    private int _tokenLoopLaunches;

    // The features the loop takes: recorded graphs and conditional nodes.
    private const CudaFeatures LoopFeatures = CudaFeatures.Graphs | CudaFeatures.GraphLoop;

    // The fewest steps a chunk timed for the choice has (a shorter one runs the formula's lane, untimed).
    private const int TimedSteps = 4;

    // The lanes' order over the four timed chunks (A B B A: a drift as the cache fills cancels).
    private static readonly int[] TimedOrder = [0, 1, 1, 0];

    // A step graph's loop: the step graph's nodes (the choice's key), then, once the loop first runs or is timed, its
    // graph and executable and the word counting its steps; or why there is none.
    private sealed class TokenLoop
    {
        public IntPtr Graph;
        public IntPtr Executable;
        public Storage? Count;
        public int Nodes;
        public string? Refused;
    }

    // The tick kernel (zero until loaded), or why it did not load.
    private IntPtr _tick;
    private string? _tickRefused;

    // The choice being measured (one at a time on a device, under _measuring): its key, a step's time (ms) of each chunk
    // timed so far, how many, and the events that time a chunk.
    private TuneKey _loopKey;
    private readonly float[] _loopTimes = new float[4];
    private int _loopTaken;
    private (IntPtr Start, IntPtr End) _loopEvents;

    void IGraphCaptureBackend.ReplayGraph(IntPtr executable, IntPtr graph, int times, ref object? loop)
    {
        MakeCurrent();
        if (times >= 2 && (_limits.Features & LoopFeatures) == LoopFeatures && (loop ??= NewLoop(graph)) is TokenLoop { Refused: null } kept)
        {
            var key = new TuneKey(TuneOp.TokenLoop, 0, kept.Nodes, 0, 0);
            ReadOnlySpan<int> lanes = [0, 1];
            int lane;
            if (ForcedTokenLoop is int forced)
            {
                lane = forced == 0 ? 0 : 1;
            }
            else if (TryTuned(key, lanes, 0, out int known) || times < TimedSteps)
            {
                lane = known;                                              // unsettled: the formula's (a launch a step), untimed
            }
            else
            {
                MeasureTokenLane(key, executable, graph, kept, times);
                return;
            }

            // The loop's graph is made only for a chunk the loop runs: a step whose choice is a launch a step never pays
            // its instantiation (host time each recording).
            RunTokenLane(lane == 1 && Made(kept, graph) ? 1 : 0, executable, kept, times);
            return;
        }

        RunTokenLane(0, executable, null, times);
    }

    void IGraphCaptureBackend.DestroyLoop(object loop)
    {
        if (loop is not TokenLoop { Executable: not 0 } made)
        {
            return;
        }

        lock (_graphHandles)
        {
            if (IsDisposed || !_graphHandles.Remove((made.Executable, made.Graph)))
            {
                return;                                                    // the dispose destroyed it already
            }
        }

        MakeCurrent();
        cuGraphExecDestroy(made.Executable);
        cuGraphDestroy(made.Graph);
        GraphDestroyed();
        made.Count?.Release();
    }

    // Runs `times` replays of `executable` by `lane`: 0 a launch each, 1 one launch of `loop` (made; its count set first).
    private void RunTokenLane(int lane, IntPtr executable, TokenLoop? loop, int times)
    {
        using var use = UseStream();
        if (lane == 1 && loop is { Executable: not 0 })
        {
            Check(cuMemsetD32Async(P(loop.Count!), (uint)times, 1, _stream), nameof(cuMemsetD32Async));
            Check(cuGraphLaunch(loop.Executable, _stream), nameof(cuGraphLaunch));
            Interlocked.Increment(ref _tokenLoopLaunches);
            return;
        }

        for (int i = 0; i < times; i++)
        {
            Check(cuGraphLaunch(executable, _stream), nameof(cuGraphLaunch));
        }
    }

    // Runs and times this chunk by the lane its turn names (TimedOrder), waiting for it to end; after the fourth, keeps the
    // choice (a CudaBackend.Tuning measured choice, saved with the others). The loop's graph is made before the first
    // timed chunk (its instantiation outside every timing); where the driver refuses it, the chunk runs a launch a step.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void MeasureTokenLane(TuneKey key, IntPtr executable, IntPtr graph, TokenLoop loop, int times)
    {
        using var operation = EnterOperation();
        lock (_measuring)
        {
            if (TryTuned(key, [0, 1], 0, out int settled) || !Made(loop, graph))
            {
                RunTokenLane(settled == 1 && Made(loop, graph) ? 1 : 0, executable, loop, times);   // settled meanwhile, or no loop
                return;
            }

            if (_loopKey != key)
            {
                (_loopKey, _loopTaken) = (key, 0);                       // another step's measurement starts over
            }

            if (_loopEvents.Start == IntPtr.Zero)
            {
                Check(cuEventCreate(out var start, 0), nameof(cuEventCreate));
                Check(cuEventCreate(out var end, 0), nameof(cuEventCreate));
                _loopEvents = (start, end);
            }

            int lane = TimedOrder[_loopTaken];
            using (UseStream())
            {
                Check(cuEventRecord(_loopEvents.Start, _stream), nameof(cuEventRecord));
            }

            RunTokenLane(lane, executable, loop, times);
            using (UseStream())
            {
                Check(cuEventRecord(_loopEvents.End, _stream), nameof(cuEventRecord));
            }

            Check(cuEventSynchronize(_loopEvents.End), nameof(cuEventSynchronize));
            Check(cuEventElapsedTime(out float ms, _loopEvents.Start, _loopEvents.End), nameof(cuEventElapsedTime));
            _loopTimes[_loopTaken++] = ms / times;
            if (_loopTaken < TimedOrder.Length)
            {
                return;
            }

            // A step's time by the loop over a step's time by a launch each (each lane's two chunks added): the chunks are
            // the lanes timed head to head inside the real step (A B B A), so the faster wins by any amount, a tie within the
            // margin (TuneTiming.Margin) too, whatever the lanes' launches (the owner's tie rule).
            float ratio = (_loopTimes[1] + _loopTimes[2]) / (_loopTimes[0] + _loopTimes[3]);
            int chosen = ratio < 1f ? 1 : 0;
            bool tie = ratio >= TuneTiming.Margin && ratio * TuneTiming.Margin <= 1f;
            _loopTaken = 0;
            KeepMeasured(key, [0, 1], 0, chosen, LogTuning ? [1f, ratio] : null, LogTuning ? [float.NaN] : null, LogTuning
                ? string.Create(System.Globalization.CultureInfo.InvariantCulture,
                    $"decoding chunks as they ran, {TimedOrder.Length} in the order A B B A, a step's device time: a launch a step {1000 * _loopTimes[0]:F1} and {1000 * _loopTimes[3]:F1} us, the loop {1000 * _loopTimes[1]:F1} and {1000 * _loopTimes[2]:F1} us")
                : "", tie ? new List<int> { chosen, 1 - chosen } : null);
        }
    }

    // Step graph `graph`'s loop before it is made: its nodes' count.
    private static TokenLoop NewLoop(IntPtr graph)
    {
        nuint nodes = 0;
        return new TokenLoop { Nodes = cuGraphGetNodes(graph, null, &nodes) == 0 ? (int)nodes : 0 };
    }

    // Whether `loop` (of step graph `graph`) is made: made here the first time it is asked for; false where it cannot be
    // (its Refused says why, and the steps are then launched one by one).
    private bool Made(TokenLoop loop, IntPtr graph)
    {
        if (loop.Executable == IntPtr.Zero && loop.Refused is null)
        {
            MakeLoop(loop, graph);
        }

        return loop.Executable != IntPtr.Zero;
    }

    // Makes the loop of step graph `graph` into `loop`, or says in its Refused why there is none.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void MakeLoop(TokenLoop loop, IntPtr graph)
    {
        IntPtr tick = TickKernel();
        if (tick == IntPtr.Zero)
        {
            loop.Refused = _tickRefused;
            KeepPath($"the token loop: its kernel did not load ({_tickRefused}); each decoding step launched on its own");
            return;
        }

        IntPtr outer = IntPtr.Zero, executable = IntPtr.Zero;
        Storage? count = null;
        using var quiet = DeviceException.Handled();
        try
        {
            Check(cuGraphCreate(out outer, 0), nameof(cuGraphCreate));
            ulong handle;
            Check(cuGraphConditionalHandleCreate(out handle, outer, _context, 1, 1), nameof(cuGraphConditionalHandleCreate));   // 1 at each launch

            // CUgraphNodeParams (256 bytes): the type (CU_GRAPH_NODE_TYPE_CONDITIONAL, 13), then at 16 the conditional
            // node's: its handle, its type (CU_GRAPH_COND_TYPE_WHILE, 1), one body graph, where the driver writes its
            // array of them, and the context.
            byte* node = stackalloc byte[256];
            new Span<byte>(node, 256).Clear();
            *(int*)node = 13;
            *(ulong*)(node + 16) = handle;
            *(int*)(node + 24) = 1;
            *(uint*)(node + 28) = 1;
            *(IntPtr*)(node + 40) = _context;
            Check(cuGraphAddNode_v2(out _, outer, null, null, 0, node), nameof(cuGraphAddNode_v2));
            IntPtr body = **(IntPtr**)(node + 32);
            Check(cuGraphAddChildGraphNode(out IntPtr step, body, null, 0, graph), nameof(cuGraphAddChildGraphNode));

            // The tick after the step: CUDA_KERNEL_NODE_PARAMS_v2 (72 bytes): the function, a block of 32, its two
            // parameters (the count's address and the handle), the current context.
            count = Allocate(1, zeroed: false);
            ulong countAt = P(count);
            void** arguments = stackalloc void*[2];
            arguments[0] = &countAt;
            arguments[1] = &handle;
            byte* kernel = stackalloc byte[72];
            new Span<byte>(kernel, 72).Clear();
            *(IntPtr*)kernel = tick;
            *(uint*)(kernel + 8) = 1;
            *(uint*)(kernel + 12) = 1;
            *(uint*)(kernel + 16) = 1;
            *(uint*)(kernel + 20) = 32;
            *(uint*)(kernel + 24) = 1;
            *(uint*)(kernel + 28) = 1;
            *(void***)(kernel + 40) = arguments;
            Check(cuGraphAddKernelNode_v2(out _, body, &step, 1, kernel), nameof(cuGraphAddKernelNode_v2));
            Check(cuGraphInstantiateWithFlags(out executable, outer, 0), nameof(cuGraphInstantiateWithFlags));
            using (UseStream())
            {
                Check(cuGraphUpload(executable, _stream), nameof(cuGraphUpload));
            }
        }
        catch (Exception e) when (e is CudaException or EntryPointNotFoundException)
        {
            if (executable != IntPtr.Zero)
            {
                cuGraphExecDestroy(executable);
            }

            if (outer != IntPtr.Zero)
            {
                cuGraphDestroy(outer);
            }

            count?.Release();
            loop.Refused = e.Message;
            KeepPath($"the token loop: the driver refused its graph ({e.Message}); each decoding step launched on its own");
            return;
        }

        lock (_graphHandles)
        {
            _graphHandles.Add((executable, outer));                        // destroyed by the dispose if its owner has not
        }

        GraphCreated();
        (loop.Graph, loop.Executable, loop.Count) = (outer, executable, count);
    }

    // The tick kernel, loaded the first time (zero where it does not load: _tickRefused says why). A text the device
    // runs as one that loads only plain texts (IDRAK_CUDA_HIDE=plain) refuses it as intended; elsewhere a refusal is the
    // generator's fault (a failure the proof reports).
    private IntPtr TickKernel()
    {
        if (_tick != IntPtr.Zero || _tickRefused is not null)
        {
            return _tick;
        }

        lock (_typedLock)
        {
            if (_tick != IntPtr.Zero || _tickRefused is not null)
            {
                return _tick;
            }

            string what = "the token loop's kernel";
            if (LoadModuleText(what, PtxKernels.TokenLoopTick(), out string? reason) is { } loaded)
            {
                using var quiet = DeviceException.Handled();
                try
                {
                    var function = loaded.Function(PtxKernels.TokenLoopTickName, 2, 0, -1);
                    loaded.Publish();
                    _tick = function;
                }
                catch (CudaException e)
                {
                    reason = e.Message;
                }
            }

            if (_tick == IntPtr.Zero)
            {
                _tickRefused = reason ?? "not loaded";
                if (!_limits.PlainOnly)
                {
                    KeepFailure($"{what}: {_tickRefused}");
                }
            }

            return _tick;
        }
    }
}
