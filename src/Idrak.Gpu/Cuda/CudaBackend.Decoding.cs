// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.InteropServices;
using static Idrak.Gpu.Cuda.CudaDriver;

namespace Idrak.Gpu.Cuda;

// Fused inference kernels, incremental-decoding kernels and CUDA Graph capture/replay.
internal sealed unsafe partial class CudaBackend : IGraphCaptureBackend
{
    public override void ScaleMaskSoftmaxKernel(Storage x, Storage? mask, Storage y, int rows, int cols, int maskRows, float scale) =>
        LaunchRows(_k.ScaleMaskSoftmaxF32, rows, P(x), mask is null ? P(x) : P(mask), P(y),
            U(cols), U(Math.Max(maskRows, 1)), F(scale), U(mask is null ? 0 : 1), U(rows));

    [ReadsStored(nameof(gamma), nameof(beta))]
    public override void LayerNormFusedKernel(Storage x, Storage gamma, Storage beta, Storage y, int rows, int cols, float eps)
    {
        // A gain or shift kept as stored: the stored operands' kernel of its type (each read through its type, or float32's
        // words where the other is float32), else the host's.
        if (StoredPair(gamma, beta) is { } stored)
        {
            if (stored.Loaded)
            {
                LaunchRows(stored.LayerNorm, rows, P(x), P(gamma), P(beta), P(y), U(cols), F(eps), U(StoredFlags(gamma, beta)), U(rows));
            }
            else
            {
                base.LayerNormFusedKernel(x, gamma, beta, y, rows, cols, eps);
            }

            return;
        }

        LaunchRows(_k.LayernormFusedF32, rows, P(x), P(gamma), P(beta), P(y), U(cols), F(eps), U(rows));
    }

    public override void LayerNormTrainKernel(Storage x, Storage gamma, Storage beta, Storage y, Storage stats, int rows, int cols, float eps)
    {
        if (StoredPair(gamma, beta) is not null)
        {
            base.LayerNormTrainKernel(x, gamma, beta, y, stats, rows, cols, eps);   // kept as stored: the host's reads it through its type
            return;
        }

        LaunchRows(_k.LayernormTrainF32, rows, P(x), P(gamma), P(beta), P(y), P(stats), U(cols), F(eps), U(rows));
    }

    public override void LayerNormBackwardKernel(Storage x, Storage gamma, Storage dy, Storage stats, Storage? dx, Storage? dgamma, Storage? dbeta, int rows, int cols)
    {
        if (dx is not null)
        {
            LaunchRows(_k.LayernormBwdF32, rows, P(x), P(gamma), P(dy), P(stats), P(dx), U(cols), U(rows));
        }

        if (dgamma is not null || dbeta is not null)
        {
            // Chunks of rows in parallel; several chunks' sums are added in chunk order by fold_chunks_f32 (rule 86).
            const int Chunk = 64;
            int chunks = (rows + Chunk - 1) / Chunk;
            var partials = chunks > 1 ? Allocate(2 * chunks * cols, zeroed: false) : null;
            try
            {
                Launch(_k.LayernormBwdParamsF32, (uint)((cols + _shapes.BlockSize - 1) / _shapes.BlockSize), (uint)chunks, 1, (uint)_shapes.BlockSize, 1,
                    P(x), P(dy), P(stats), dgamma is null ? 0UL : P(dgamma), dbeta is null ? 0UL : P(dbeta), partials is null ? P(x) : P(partials), U(rows), U(cols), U(Chunk));
                if (partials is not null)
                {
                    if (dgamma is not null)
                    {
                        Launch1D(_k.FoldChunksF32, cols, P(partials), P(dgamma), U(cols), U(chunks), U(cols));
                    }

                    if (dbeta is not null)
                    {
                        Launch1D(_k.FoldChunksF32, cols, P(partials) + (ulong)chunks * (ulong)cols * 4, P(dbeta), U(cols), U(chunks), U(cols));
                    }
                }
            }
            finally
            {
                partials?.Release();                                           // reused in stream order
            }
        }
    }

    [ReadsStored(nameof(bias))]
    public override void BiasGeluKernel(Storage x, Storage bias, Storage y, int n, int cols)
    {
        if (StoredRowVector(x, bias, y, n / Math.Max(1, cols), cols, gelu: true))
        {
            return;                                                         // a bias kept as stored, read through its type
        }

        Launch1D(_k.BiasGeluF32, n, P(x), P(bias), P(y), U(cols), U(n));
    }

    public override void DecoderMaskKernel(Storage position, Storage mask, int rows, int capacity)
    {
        int n = rows * capacity;
        Launch1D(_k.DecoderMaskF32, n, P(position), P(mask), U(capacity), U(n));
    }

    public override void KeyValueWriteKernel(Storage source, Storage cache, Storage position, int heads, int steps, int capacity, int dim)
    {
        int n = heads * steps * dim;
        Launch1D(_k.KvWriteF32, n, P(source), P(cache), P(position), U(steps * dim), U(capacity * dim), U(dim), U(n));
    }

    [ReadsStored(nameof(ids))]
    public override void SampleRowsKernel(Storage logits, Storage ids, Storage stats, Storage step, int rows, int vocabulary,
        int rowStride, int rowOffset, float temperature, int topK, float topP, float minP, uint seed)
    {
        if (ids.OtherWords && !IndexWords(ids))
        {
            // The kernel stores int32 words (the sampler's ids, Tensor.ZeroIndices); ids of another type the host's.
            base.SampleRowsKernel(logits, ids, stats, step, rows, vocabulary, rowStride, rowOffset, temperature, topK, topP, minP, seed);
            return;
        }

        float invT = 1f / MathF.Max(temperature, 1e-3f);
        if (topK <= 0 || topK > PtxKernels.CandidateSlots || vocabulary <= 4 * PtxKernels.CandidateSlice)
        {
            LaunchRows(_k.SampleRowsF32, rows, _shapes.SamplerThreads, P(logits), P(ids), P(stats), P(step),
                U(vocabulary), U(rowStride), U(rowOffset), F(invT), U(topK), F(topP), F(minP), seed, U(rows), U(rows));
            return;
        }

        // Top-k over a large vocabulary: many blocks each keep their slice's candidates, then one block per row samples
        // among them (every token top-k keeps is a candidate; see PtxKernels.TopKCandidates).
        int blocks = (vocabulary + PtxKernels.CandidateSlice - 1) / PtxKernels.CandidateSlice, slots = blocks * PtxKernels.CandidateSlots;
        // Greedy rows (top-k 1; min-p at most 0.5, which can never raise the cut-off past the best score): the candidate
        // kernel's last block per row also writes the token and statistics of a row with one best score, exactly those the
        // sampling kernel writes for it, so that kernel's dozen passes over the row's candidates run only for rows with ties,
        // +∞ or nothing finite (PtxKernels.GreedyFinish). Still two launches.
        bool greedy = GreedyRows && topK == 1 && minP <= 0.5f;
        var candidates = Allocate(rows * slots, zeroed: false);
        var indices = Allocate(rows * slots, zeroed: false);
        var flags = Allocate(rows, zeroed: true);
        var parts = greedy ? Allocate(rows * blocks * 3, zeroed: false) : null;
        var pending = greedy ? Allocate(rows, zeroed: false) : null;
        try
        {
            if (parts is not null && pending is not null)
            {
                LaunchRows(_k.TopkGreedyF32, rows * blocks, P(logits), P(candidates), P(indices), P(flags), P(ids), P(stats), P(step), P(parts),
                    P(SplitCounters(rows)), P(pending), U(vocabulary), U(rowStride), U(rowOffset), F(invT), U(topK), U(blocks), U(rows), U(rows * blocks));
                LaunchRows(_k.SampleCandidatesGreedyF32, rows, P(logits), P(ids), P(stats), P(step), P(candidates), P(indices), P(flags), P(pending),
                    U(vocabulary), U(rowStride), U(rowOffset), F(invT), U(topK), F(topP), F(minP), seed, U(rows), U(slots), U(rows));
                return;
            }

            LaunchRows(_k.TopkCandidatesF32, rows * blocks, P(logits), P(candidates), P(indices), P(flags),
                U(vocabulary), U(rowStride), U(rowOffset), F(invT), U(topK), U(blocks), U(rows * blocks));
            LaunchRows(_k.SampleCandidatesF32, rows, P(logits), P(ids), P(stats), P(step), P(candidates), P(indices), P(flags),
                U(vocabulary), U(rowStride), U(rowOffset), F(invT), U(topK), F(topP), F(minP), seed, U(rows), U(slots), U(rows));
        }
        finally
        {
            candidates.Release();
            indices.Release();
            flags.Release();
            parts?.Release();
            pending?.Release();
        }
    }

    /// <summary>Tests and benchmarks: false samples greedy rows through the two candidate kernels alone, as before.</summary>
    internal static bool GreedyRows { get; set; } = true;

    [ReadsStored(nameof(history), nameof(length))]
    public override void PenalizeRowsKernel(Storage logits, Storage work, Storage history, Storage length, int rows, int vocabulary,
        int rowStride, int rowOffset, int capacity, int lastN, float repeat, float presence, float frequency)
    {
        if (!IndexWords(history) && (!history.Typed || history.Type.Native == NativeKind.Float32) && rows > 0)
        {
            // A float32 history's ids made int32 words first, as the CPU reads them (index_words_f32: truncated toward zero,
            // NaN as -1, which the kernel skips as an id outside the vocabulary), penalize_rows_f32 reading index words.
            int n = rows * capacity;
            var words = Allocate(Idrak.Abstraction.Types.I32.Type, n, zeroed: false);
            try
            {
                MakeIndexWords(history, words, n);
                PenalizeRowsKernel(logits, work, words, length, rows, vocabulary, rowStride, rowOffset, capacity, lastN, repeat, presence, frequency);
            }
            finally
            {
                words.Release();                                              // reused in stream order
            }

            return;
        }

        LaunchRows(_k.PenalizeRowsF32, rows, P(logits), P(work), P(history), P(length),
            U(vocabulary), U(rowStride), U(rowOffset), U(capacity), U(Math.Min(lastN, capacity)), F(repeat), F(presence), F(frequency), U(rows), U(rows));
    }

    [ReadsStored(nameof(ids), nameof(history), nameof(length))]
    public override void HistoryPushKernel(Storage ids, Storage history, Storage length, int rows, int capacity)
    {
        if (rows > 0 && IndexWords(ids) != IndexWords(history) && (IndexWords(ids) || FloatIds(ids)) && (IndexWords(history) || FloatIds(history)))
        {
            // The ids in the history's form first, as the CPU writes an id into a history of the other form: int32 ids made
            // float values (Copy: each its nearest float), float32 ids made int32 words (truncated toward zero, NaN as -1).
            var held = IndexWords(history) ? Allocate(Idrak.Abstraction.Types.I32.Type, rows, zeroed: false) : Allocate(rows, zeroed: false);
            try
            {
                if (IndexWords(history))
                {
                    MakeIndexWords(ids, held, rows);
                }
                else
                {
                    Copy(ids, held, rows);
                }

                HistoryPushKernel(held, history, length, rows, capacity);
            }
            finally
            {
                held.Release();                                               // reused in stream order
            }

            return;
        }

        Launch1D(_k.HistoryPushF32, rows, P(ids), P(history), P(length), U(capacity), U(rows), U(rows));
    }

    // The recording's operation scope (the move guard), from BeginCapture to its end: no move while it records, and its own
    // operations never wait for one.
    private OperationScope _recording;

    // Steps are recorded where the driver records graphs (CudaFeatures.Graphs: a CUDA 11.4 driver); else they run as they
    // are, launch by launch.
    bool IGraphCaptureBackend.CaptureEnabled => GraphsRecorded;

    void IGraphCaptureBackend.BeginCapture()
    {
        var operation = EnterOperation();                          // before the stream gate, as every operation
        MakeCurrent();
        try
        {
            _streamGate.EnterWriteLock();                          // other threads' stream work waits for the recording
        }
        catch
        {
            operation.Dispose();
            throw;
        }

        try
        {
            lock (_pool)
            {
                if (_captureFree is not null)
                {
                    throw new InvalidOperationException("A graph is already being recorded on this device.");
                }

                _captureFree = new Stack<CudaBlock>?[SizeClasses.Count];
                _captureThread = Environment.CurrentManagedThreadId;
            }

            int result = cuStreamBeginCapture(_stream, StreamCaptureModeRelaxed);
            if (result != 0)
            {
                lock (_pool)
                {
                    _captureFree = null;
                    _captureThread = 0;
                }

                Check(result, nameof(cuStreamBeginCapture));
            }

            _recording = operation;
            StepRecordingBegins();                                 // the decoding step's tie sets this recording asks (CudaBackend.Retime.cs)
        }
        catch
        {
            _streamGate.ExitWriteLock();
            operation.Dispose();
            throw;
        }
    }

    (IntPtr Executable, IntPtr Graph, List<Storage> Owned) IGraphCaptureBackend.EndCapture()
    {
        MakeCurrent();
        try
        {
            var owned = TakeCaptureBlocks();
            Check(cuStreamEndCapture(_stream, out IntPtr graph), nameof(cuStreamEndCapture));
            int result;
            IntPtr executable;
            try
            {
                result = cuGraphInstantiateWithFlags(out executable, graph, 0);
            }
            catch (EntryPointNotFoundException)
            {
                // A driver before CUDA 11.4 has no cuGraphInstantiateWithFlags: the recording fails as any refused one
                // does (its caller runs the steps as they are).
                cuGraphDestroy(graph);
                owned.ForEach(o => o.Release());
                throw new CudaException("the CUDA driver has no cuGraphInstantiateWithFlags (CUDA 11.4): graphs are not recorded");
            }

            if (result != 0)
            {
                cuGraphDestroy(graph);
                owned.ForEach(o => o.Release());
                Check(result, nameof(cuGraphInstantiateWithFlags));
            }

            // Uploaded now, on the work stream, rather than by its first launch (whose time the token loop's measured
            // choice reads: CudaBackend.Loop.cs).
            result = cuGraphUpload(executable, _stream);
            if (result != 0)
            {
                cuGraphExecDestroy(executable);
                cuGraphDestroy(graph);
                owned.ForEach(o => o.Release());
                Check(result, nameof(cuGraphUpload));
            }

            GraphCreated();
            var record = new CudaGraphRecord(executable, graph);
            HoldGraph(record);                                             // destroyed by the dispose if its owner has not
            StepRecorded(executable);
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
            var owned = TakeCaptureBlocks();
            if (cuStreamEndCapture(_stream, out IntPtr graph) == 0 && graph != IntPtr.Zero)
            {
                cuGraphDestroy(graph);
            }

            return owned;
        }
        finally
        {
            EndRecording();
        }
    }

    private void EndRecording()
    {
        _stepRecording = false;
        if (_streamGate.IsWriteLockHeld)
        {
            _streamGate.ExitWriteLock();
            var operation = _recording;
            _recording = default;
            operation.Dispose();
        }
    }

    /// <summary>Ends capture-mode allocation and wraps the blocks freed during capture as storages the graph owns.</summary>
    private List<Storage> TakeCaptureBlocks()
    {
        lock (_pool)
        {
            var owned = new List<Storage>();
            foreach (var bucket in _captureFree ?? [])
            {
                if (bucket is null)
                {
                    continue;
                }

                foreach (var block in bucket)
                {
                    // Re-count them as in use; releasing the storage later returns them to the shared pool.
                    if (block.OnHost)
                    {
                        _memory.Offloaded(BlockBytes(block.Capacity));
                    }
                    else
                    {
                        _memory.Reused(BlockBytes(block.Capacity));
                    }

                    owned.Add(new CudaStorage(this, block, block.Capacity));
                }
            }

            _captureFree = null;
            _captureThread = 0;
            return owned;
        }
    }

    void IGraphCaptureBackend.ReplayGraph(IntPtr executable)
    {
        MakeCurrent();
        using var use = UseStream();
        Check(cuGraphLaunch(executable, _stream), nameof(cuGraphLaunch));
    }

    void IGraphCaptureBackend.DestroyGraph(IntPtr executable, IntPtr graph)
    {
        var handle = GCHandle.FromIntPtr(graph);
        var record = (CudaGraphRecord)handle.Target!;
        handle.Free();
        if (!TakeGraph(record))
        {
            return;                                                        // the dispose destroyed it already
        }

        MakeCurrent();
        cuGraphExecDestroy(record.Executable);
        cuGraphDestroy(record.Graph);
        GraphDestroyed();
    }

    // The step graph a caller's graph slot names (EndCapture: a handle to its record).
    private static IntPtr StepGraph(IntPtr graph) => ((CudaGraphRecord)GCHandle.FromIntPtr(graph).Target!).Graph;
}
