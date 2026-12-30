// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Collections.Concurrent;
using System.Globalization;
using System.Numerics;
using System.Text;
using Idrak.Abstraction;
using Idrak.Abstraction.Operations;
using static Idrak.Gpu.Cuda.CudaDriver;

namespace Idrak.Gpu.Cuda;

// The operations over stored element types (Backend.Stored.cs) with kernels made at run time from the type's block program
// (PtxKernels.Stored.cs), so any type that says how a block decodes multiplies here as it is stored: a weight is never
// expanded, only the tile (or the word) a thread is multiplying. A type without a program takes the host fallback. Each
// kernel is compiled once per program signature and shape choice, and kept until the backend is disposed.
internal sealed unsafe partial class CudaBackend
{
    private enum StoredKernelKind : byte
    {
        Few,
        Tile,
        TileTransposed,
        Tensor,
        TensorTransposed,
        Rows,
        Gather,
        Expand,
        Write,
        Experts,
        ExpertsAcross,
        AttentionRows,
        AttentionTiled,
        AttentionWide,
        TensorHalf,
        TensorHalfTransposed,
        RowShifts,
        ColumnShifts,
    }

    // A stored kernel: what it does, the program it is made from (its content, never a type's name) and what it is cut to.
    // Whole, Width and Panels: PtxKernels.StoredSource's. Activation: the gated experts', none of them -1.
    private readonly record struct StoredKernel(StoredKernelKind Kind, string Program, StoredScaleShape Scales, bool Skewed, PtxKernels.StoredFewShape Few = default,
        int Rows = 0, int Columns = 0, int Whole = 0, int Width = 1, PtxKernels.WideAttentionShape Wide = default, int Activation = -1, int Stretch = 0, bool Tail = false, bool Panels = false);

    private readonly ConcurrentDictionary<StoredKernel, IntPtr> _storedKernels = new();
    // A gate a kernel: one thread compiles it, others that want it wait, and different kernels compile side by side.
    private readonly ConcurrentDictionary<StoredKernel, object> _storedGates = new();
    private long _storedCompileTicks;

    /// <summary>Kernels compiled from block programs on this device so far (tests and diagnostics).</summary>
    internal int StoredKernelCount => _storedKernels.Count;

    /// <summary>The time those kernels took to write and compile, each one's added up (tests and benchmarks).</summary>
    internal TimeSpan StoredCompileTime => System.Diagnostics.Stopwatch.GetElapsedTime(0, Interlocked.Read(ref _storedCompileTicks));

    // The kernel's function, its text written and compiled the first time (one thread compiles, others wait for it).
    private IntPtr StoredFunction(in StoredKernel kernel, StoredFormat format, BlockProgram? encoder = null)
    {
        if (_storedKernels.TryGetValue(kernel, out IntPtr function))
        {
            return function;
        }

        lock (_storedGates.GetOrAdd(kernel, static _ => new object()))
        {
            if (_storedKernels.TryGetValue(kernel, out function))
            {
                return function;
            }

            long started = System.Diagnostics.Stopwatch.GetTimestamp();
            var source = new PtxKernels.StoredSource(format, kernel.Scales, kernel.Skewed, kernel.Whole, kernel.Width, kernel.Panels);
            string text = kernel.Kind switch
            {
                StoredKernelKind.Few => PtxKernels.StoredFew(source, kernel.Few),
                StoredKernelKind.Tile => PtxKernels.StoredTile(source, kernel.Rows, kernel.Columns, transposed: false),
                StoredKernelKind.TileTransposed => PtxKernels.StoredTile(source, kernel.Rows, kernel.Columns, transposed: true),
                StoredKernelKind.Tensor => PtxKernels.StoredTensor(source, transposed: false, half: false, kernel.Rows),
                StoredKernelKind.TensorTransposed => PtxKernels.StoredTensor(source, transposed: true, half: false, kernel.Rows),
                StoredKernelKind.TensorHalf => PtxKernels.StoredTensor(source, transposed: false, half: true, kernel.Rows),
                StoredKernelKind.TensorHalfTransposed => PtxKernels.StoredTensor(source, transposed: true, half: true, kernel.Rows),
                StoredKernelKind.RowShifts => PtxKernels.StoredShifts(source, columns: false),
                StoredKernelKind.ColumnShifts => PtxKernels.StoredShifts(source, columns: true),
                StoredKernelKind.Rows => PtxKernels.StoredRows(source, gathered: false, kernel.Columns),
                StoredKernelKind.Gather => PtxKernels.StoredRows(source, gathered: true, kernel.Columns),
                StoredKernelKind.Expand => PtxKernels.StoredExpand(source),
                StoredKernelKind.Experts => PtxKernels.StoredExperts(source, kernel.Rows, kernel.Columns, stretch: kernel.Stretch, tail: kernel.Tail),
                StoredKernelKind.ExpertsAcross => PtxKernels.StoredExperts(source, kernel.Rows, kernel.Columns, across: true, kernel.Activation),
                StoredKernelKind.AttentionRows => PtxKernels.StoredAttention(source, tiled: false),
                StoredKernelKind.AttentionTiled => PtxKernels.StoredAttention(source, tiled: true),
                StoredKernelKind.AttentionWide => PtxKernels.WideAttention(source, kernel.Wide),
                _ => PtxKernels.StoredWrite(format, encoder!),
            };
            MakeCurrent();
            string what = $"the {kernel.Kind} kernel of a block program ({format.Program})";
            IntPtr module = LoadModule(text, what);
            fixed (byte* entry = Encoding.ASCII.GetBytes(PtxKernels.StoredEntry + "\0"))
            {
                Check(cuModuleGetFunction(out function, module, entry), $"cuModuleGetFunction({what})");
            }

            if (AtLaunch(kernel) is > 0 and var shared)
            {
                Check(cuFuncSetAttribute(function, FunctionAttributeMaxDynamicSharedSizeBytes, shared), $"cuFuncSetAttribute({what})");
            }

            // Its name in profiles and errors: what it does and the program, by content.
            AddSignatures([new(function, (string.Create(CultureInfo.InvariantCulture, $"stored {kernel.Kind} {kernel.Program.AsSpan(0, 8)}"), PtxKernels.ParameterCountsOf(text)[PtxKernels.StoredEntry]))]);
            _storedKernels[kernel] = function;
            Interlocked.Add(ref _storedCompileTicks, System.Diagnostics.Stopwatch.GetTimestamp() - started);
            return function;
        }
    }

    // The shared memory a kernel takes at launch: the tensor-core products' tall tiles.
    private static int AtLaunch(in StoredKernel kernel) => kernel.Rows > PtxKernels.TensorTile
        && kernel.Kind is StoredKernelKind.Tensor or StoredKernelKind.TensorTransposed or StoredKernelKind.TensorHalf or StoredKernelKind.TensorHalfTransposed ? PtxKernels.TallShared : 0;

    // The kernels of choices still to be measured that compile beside the calls, by the choice they are for.
    private readonly ConcurrentDictionary<TuneKey, Task> _storedCandidates = new();

    // Whether the kernels of a choice's candidates are there to be measured. The first call compiles only the formula's
    // (`first`) and leaves the others to threads of their own: it, and the calls until they are done, run on that one, so a
    // type's first product waits for one compilation, not for all of them. Results never depend on the choice.
    private bool StoredCandidates(TuneKey key, StoredFormat format, StoredKernel first, StoredKernel[] kernels)
    {
        if (!ComputeResources.AllowParallel || kernels.All(_storedKernels.ContainsKey))
        {
            _storedCandidates.TryRemove(key, out _);
            return true;
        }

        if (_storedCandidates.TryGetValue(key, out var compiling))
        {
            if (compiling.IsCompleted)
            {
                compiling.GetAwaiter().GetResult();                        // the driver's error, if one did not compile
            }

            return compiling.IsCompleted;
        }

        StoredFunction(first, format);
        // Started only once it is the one kept: the backend's release waits for every task there is.
        var task = new Task(() => CompileStored(format, kernels), TaskCreationOptions.DenyChildAttach);
        if (_storedCandidates.TryAdd(key, task))
        {
            task.Start(TaskScheduler.Default);
        }

        return false;
    }

    /// <summary>Whether kernels of choices still to be measured are compiling (tests and benchmarks: a call after they are measures them).</summary>
    internal bool StoredCandidatesCompiling => _storedCandidates.Values.Any(c => !c.IsCompleted);

    // Waits for the kernels still compiling (the backend's release). Their errors are nobody's then.
    private void AwaitStoredCandidates()
    {
        foreach (var compiling in _storedCandidates.Values)
        {
            ((IAsyncResult)compiling).AsyncWaitHandle.WaitOne();
        }

        _storedCandidates.Clear();
    }

    // The kernels of the choices about to be measured, compiled on as many threads as the library may use: most of the time
    // of a type's first product is the driver compiling them.
    private void CompileStored(StoredFormat format, StoredKernel[] kernels)
    {
        if (ComputeResources.AllowParallel && kernels.Any(k => !_storedKernels.ContainsKey(k)))
        {
            try
            {
                Parallel.ForEach(kernels.Distinct(), ComputeResources.ParallelOptions, k => StoredFunction(k, format));
            }
            catch (AggregateException failed)
            {
                // The driver's own error, as a kernel compiled alone reports it.
                System.Runtime.ExceptionServices.ExceptionDispatchInfo.Throw(failed.InnerExceptions[0]);
            }
        }
    }

    // A stored matrix as a call reads it: n rows of k values with their scales.
    private readonly record struct StoredOperand(StoredFormat Format, Storage Weight, Storage? Scales, Storage? Zeros, StoredScales Layout, int K, int RowWords = 0)
    {
        // RowWords: rows padded to so many whole words (0: they follow one another).
        public long RowBytes => RowWords > 0 ? (long)RowWords * sizeof(float) : (long)Format.Bytes(K);

        // Rows that are not whole words start within one, every other row or so.
        public bool Skewed => RowBytes % 4 != 0 && Format.Stretch > 0;

        public StoredScaleShape Shape => StoredScaleShape.Of(Scales is not null, Zeros is not null, Layout, K);

        // The words a load of the row at `weight` may take: rows and their first address aligned to it.
        public int WidthAt(ulong weight) => weight % 16 == 0 && RowBytes % 16 == 0 ? 4 : weight % 8 == 0 && RowBytes % 8 == 0 ? 2 : 1;

        // The whole stretches tiles of `across` values along a row (0: its steps end where the row does) lie in, and the words
        // a load takes then.
        public (int Whole, int Width) Tiled(int across = 0)
        {
            int whole = across > 0 && K % across != 0 ? 0 : Format.WholeStretchFor(K);
            return whole == 0 ? (0, 1) : (whole, Math.Min(WidthAt(P(Weight)), Format.Bytes(whole) % 16 == 0 ? 4 : Format.Bytes(whole) % 8 == 0 ? 2 : 1));
        }
    }

    private const int StoredOperandArguments = 6;

    // The arguments a kernel over stored rows ends with (PtxKernels.StoredRowParameters).
    private static void StoredArguments(Span<ulong> args, in StoredOperand w)
    {
        args[0] = P(w.Weight);
        args[1] = (ulong)w.RowBytes;
        args[2] = w.Scales is null ? 0UL : P(w.Scales);
        args[3] = w.Zeros is null ? 0UL : P(w.Zeros);
        args[4] = U(Math.Max(1, w.Layout.BlockRows));
        args[5] = U(w.Layout.ScaleColumns);
    }

    public override void StoredMatMulKernel(Storage x, Storage weight, Storage? scales, Storage? zeros, Storage y, int m, int n, int k, StoredScales layout)
    {
        if (StoredFormat.Of(weight.ElementType) is not { } format)
        {
            base.StoredMatMulKernel(x, weight, scales, zeros, y, m, n, k, layout);
            return;
        }

        if (m == 0 || n == 0)
        {
            return;
        }

        if (k == 0)
        {
            FillKernel(y, m * n, 0f);
            return;
        }

        var w = new StoredOperand(format, weight, scales, zeros, layout, k);
        // The row counts the float32 product takes its few-row kernel for (BatchedMatMulKernel), whose slices of k this one
        // sums: the two agree bit for bit on every shape.
        if (m <= FewRowGroups * PtxKernels.GemvRows && (long)n * k >= 1 << 16)
        {
            StoredFewRows(w, x, y, m, n);
            return;
        }

        StoredTiles(w, x, y, m, n, transposed: false);
    }

    /// <summary>
    /// How the few-row stored product is cut (<c>slices</c>, or <c>slices/bytes</c>), instead of the measured cut: the slices
    /// of k a thread sums (4, 8, 16 or 32) and the bytes of each stored row a block reads at a time (0: each thread its own
    /// words). IDRAK_CUDA_STORED_FEW sets it at start. Results never depend on it.
    /// </summary>
    internal static (int Chains, int Stage)? StoredFewCut { get; set; } = Pair(Environment.GetEnvironmentVariable("IDRAK_CUDA_STORED_FEW"), '/');

    /// <summary>
    /// The tile of the stored product (<c>rows</c>x<c>columns</c>: 16 to 128 and 32 to 128, powers of two) instead of the
    /// measured one. IDRAK_CUDA_STORED_TILE sets it at start. Results never depend on it.
    /// </summary>
    internal static (int Rows, int Columns)? StoredTileCut { get; set; } = Pair(Environment.GetEnvironmentVariable("IDRAK_CUDA_STORED_TILE"), 'x');

    /// <summary>
    /// The rows of the tile of the stored product on the tensor cores (64, 128 or 256, as far as the device takes them) and
    /// whether the input is rounded once before it (1) or by every tile that reads it (0), instead of the measured ones.
    /// IDRAK_CUDA_STORED_ROWS sets it at start. Results never depend on it.
    /// </summary>
    internal static (int Rows, int Once)? StoredTensorCut { get; set; } = Pair(Environment.GetEnvironmentVariable("IDRAK_CUDA_STORED_ROWS"), '/') is { First: > 0 } cut ? cut : null;

    private static (int First, int Second)? Pair(string? text, char between)
    {
        if (string.IsNullOrWhiteSpace(text))
        {
            return null;
        }

        int at = text.IndexOf(between, StringComparison.OrdinalIgnoreCase);
        var first = at < 0 ? text.AsSpan() : text.AsSpan(0, at);
        int second = 0;
        return int.TryParse(first, NumberStyles.Integer, CultureInfo.InvariantCulture, out int one) && (at < 0 || int.TryParse(text.AsSpan(at + 1), NumberStyles.Integer, CultureInfo.InvariantCulture, out second))
            ? (one, second) : null;
    }

    // The row sums a thread of the few-row stored product keeps at most: each with an input in flight, beside a unit's values
    // and as many registers for finding and decoding them.
    private static readonly int StoredSums = PtxKernels.RowsWithin(each: 2, besides: 2 * StoredFormat.Unit);

    // The bytes of each stored row a block reads at a time when it reads them together, before the device's shared memory
    // asks for fewer: four lines, so every load is whole lines. IDRAK_CUDA_STORED_FEW sets others.
    private const int StoredStageBytes = 512;

    // Few rows through stored weights: how many slices of k a thread sums (fewer threads that each decode more of a row, or
    // more that share it), and whether a block's threads read their rows' bytes together through shared memory or each their
    // own, is measured per program and shape: a type of a few operations a value waits for memory, one of tables for its
    // decoding. A choice is chains | stage bytes << 8.
    private void StoredFewRows(in StoredOperand w, Storage x, Storage y, int m, int n)
    {
        int rows = Math.Min(PtxKernels.StoredFewRows, (int)BitOperations.RoundUpToPowerOf2((uint)m));
        int most = Math.Min(StoredFormat.Unit, StoredSums / rows);
        int stage = w.Format.Stretch == 0 || w.Skewed || !w.Format.FixedPlaces || w.K < w.Format.Stretch ? 0 : StoredStage(w, rows, most, StoredStageBytes);
        if (StoredFewCut is { } cut)
        {
            int slices = Math.Clamp((int)BitOperations.RoundUpToPowerOf2((uint)Math.Max(1, cut.Chains)), 4, most);
            LaunchStoredFew(w, x, y, m, n, rows, slices | (stage == 0 || cut.Stage <= 0 ? 0 : StoredStage(w, rows, slices, cut.Stage)) << 8);
            return;
        }

        // Each thread as many slices as it can hold, reading its own words; or the rows' bytes read together, with eight slices
        // a thread or sixteen. The cuts between never won where these were timed beside them, and each is a kernel to compile.
        Span<int> candidates = [most, 0, 0];
        int found = 1, few = Math.Min(8, most);
        if (stage > 0)
        {
            candidates[found++] = few | stage << 8;
            if (2 * few <= most)
            {
                candidates[found++] = 2 * few | stage << 8;
            }
        }
        else if (most >= 8)
        {
            candidates[found++] = most / 2;
        }

        candidates = candidates[..found];
        // Before measuring: read together, where decoding is a few operations; else each thread the most slices it can.
        int formula = stage > 0 && w.Format.Program.Tables.Count == 0 ? few | stage << 8 : most;
        var key = new TuneKey(TuneOp.StoredFewRows, w.Format.Identity, m, n, w.K, w.Shape.Identity);
        if (!TryTuned(key, candidates, formula, out int chosen))
        {
            var operand = w;
            int[] cuts = candidates.ToArray();
            chosen = !StoredCandidates(key, w.Format, FewKernel(w, P(x), m, rows, formula), [.. cuts.Select(c => FewKernel(operand, P(x), m, rows, c))]) ? formula
                : Tune(key, cuts, formula, c => LaunchStoredFew(operand, x, y, m, n, rows, c), cold: true, ready: c => LaunchStoredFew(operand, x, y, m, Math.Min(n, StoredFormat.Unit), rows, c));
        }

        LaunchStoredFew(w, x, y, m, n, rows, chosen);
    }

    // The bytes of a row read at a time: whole stretches of about `target` bytes, fewer where the device's shared memory asks
    // it; 0 when not even one fits.
    private int StoredStage(in StoredOperand w, int rows, int chains, int target)
    {
        int bytes = w.Format.Bytes(w.Format.StretchFor(w.K)), stage = Math.Max(1, target / bytes) * bytes;
        while (stage > 0 && PtxKernels.StoredFewShared(chains, rows, stage) > _limits.SharedPerBlock)
        {
            stage -= bytes;
        }

        return stage;
    }

    // The kernel of a cut: its loads as wide as the addresses and rows allow.
    private static StoredKernel FewKernel(in StoredOperand w, ulong input, int m, int rows, int cut)
    {
        int chains = cut & 0xFF, stage = cut >> 8, stretch = w.Format.StretchFor(w.K);
        int inputWidth = input % 16 == 0 && (m == 1 || w.K % 4 == 0) ? 4 : input % 8 == 0 && (m == 1 || w.K % 2 == 0) ? 2 : 1;
        int weightWidth = w.WidthAt(P(w.Weight));
        int staged = 0;
        if (stage > 0)
        {
            int bytes = w.Format.Bytes(stretch);
            staged = stage / bytes;
            weightWidth = Math.Min(weightWidth, bytes % 16 == 0 ? 4 : bytes % 8 == 0 ? 2 : 1);
        }

        return new StoredKernel(StoredKernelKind.Few, w.Format.Program.Signature, w.Shape, w.Skewed,
            new PtxKernels.StoredFewShape(stretch, chains, rows, inputWidth, weightWidth, stretch > 0 && w.K % stretch != 0, staged));
    }

    private void LaunchStoredFew(in StoredOperand w, Storage x, Storage y, int m, int n, int rows, int cut)
    {
        ulong input = P(x);
        Span<ulong> args = stackalloc ulong[5 + StoredOperandArguments];
        args[0] = input;
        args[1] = P(y);
        args[2] = U(m);
        args[3] = U(n);
        args[4] = U(w.K);
        StoredArguments(args[5..], w);
        Launch(StoredFunction(FewKernel(w, input, m, rows, cut), w.Format), (uint)((n + 31) / 32), (uint)((m + rows - 1) / rows), 1, (uint)(32 * (StoredFormat.Unit / (cut & 0xFF))), 1, args);
    }

    public override void StoredMatMulTransposedKernel(Storage g, Storage weight, Storage? scales, Storage? zeros, Storage dx, int m, int n, int k, StoredScales layout)
    {
        if (StoredFormat.Of(weight.ElementType) is not { } format)
        {
            base.StoredMatMulTransposedKernel(g, weight, scales, zeros, dx, m, n, k, layout);
            return;
        }

        if (m == 0 || n == 0 || k == 0)
        {
            return;
        }

        StoredTiles(new StoredOperand(format, weight, scales, zeros, layout, k), g, dx, m, n, transposed: true);
    }

    // The product on the tensor cores, where the float32 weights' product takes them (BatchedMatMulKernel's sizes, the precision
    // selected, the device's kernels); false to run it in float32, counted when a reduced precision was asked for.
    private bool StoredTensor(StoredOperand w, Storage x, Storage y, int m, int n, bool transposed)
    {
        int outputs = transposed ? w.K : n, inner = transposed ? n : w.K;
        var precision = MixedPrecision.Current;
        if (precision == MatMulPrecision.Float32 || !TensorCoreLarge(m, outputs, inner) && !TensorCoreSkinny(m, outputs, inner))
        {
            return false;
        }

        if ((precision != MatMulPrecision.Float8 || TensorCoreLarge(m, outputs, inner))
            && TensorProduct(w, x, y, m, outputs, inner, transposed, beta: transposed ? 1f : 0f, transB: transposed))
        {
            return true;
        }

        ReducedPrecision.InFloat32(this, transposed ? Ops.StoredMatMulTransposed : Ops.StoredMatMul, (long)m * inner + (long)inner * outputs);
        return false;
    }

    // The packed weights of a layer (W [k, n], each of its k rows padded to whole words) as a stored operand: every packed
    // format is an element type with a scale a column, one for each 32 rows of a column (their rows padded as W's), or none.
    private static StoredOperand? PackedOperand(PackedFormat format, Storage packed, Storage? scales, int n, int k)
    {
        int perWord = format.ValuesPerWord(), words = (n + perWord - 1) / perWord;
        var (type, layout) = format switch
        {
            PackedFormat.Int8 => (ElementType.Int8, new StoredScales(Math.Max(1, k), 1, n)),
            PackedFormat.Int4 => (ElementType.Int4, new StoredScales(PtxKernels.Int4Group, 1, words * perWord)),
            PackedFormat.BFloat16 => (ElementType.BFloat16, default),
            _ => (null, default(StoredScales)),
        };
        return type is not null && StoredFormat.Of(type) is { } stored && layout.HasScales == scales is not null
            ? new StoredOperand(stored, packed, scales, null, layout, n, words) : null;
    }

    // y [m, outputs] = beta · y + x [m, inner] · W on the tensor cores in the precision selected (not float32), W stored by
    // outputs or, `transposed`, by inner; false where the device has no kernel for it. The splits of the inner dimension are
    // measured under the float32 weights' own key (`transB`: how their product reads W): whichever runs first settles both,
    // so the two sum in one order and agree bit for bit.
    private bool TensorProduct(StoredOperand w, Storage x, Storage y, int m, int outputs, int inner, bool transposed, float beta, bool transB)
    {
        var precision = MixedPrecision.Current;
        int most = Math.Max(1, _limits.MaxGridY > 0 ? _limits.MaxGridY : 65535) * PtxKernels.TensorTile;
        if (TensorCoreKernels() is not { } tensorCore)
        {
            return false;
        }

        if (precision == MatMulPrecision.Float8)
        {
            if (!EightBitReady(fp8: true))
            {
                return false;
            }

            StoredEightBit(w, x, y, m, outputs, inner, transposed, beta);
            return true;
        }

        // As the float32 weights' product: in float16 every row in one launch, its lines' shifts found once.
        bool half = precision == MatMulPrecision.Float16;
        if (half && (m > most || !tensorCore.ContainsKey("line_shifts_rows_f32")))
        {
            return false;
        }

        int splitsOf = (half ? 16 : 0) + (transB && !PretransposeForTensorCores ? 1 : 0);
        var product = new StoredTensorCall(P(x), m, outputs, inner, beta, transposed, half, splitsOf);
        if (!half)
        {
            RunStoredTensor(w, product, StoredTensorTile(w, product, P(y)), P(y));
            Interlocked.Increment(ref TensorCoreLaunches);
            return true;
        }

        var shifts = Allocate(checked(m + outputs), zeroed: false);
        try
        {
            product = product with { RowShifts = P(shifts), ColumnShifts = P(shifts) + (ulong)m * sizeof(float) };
            LineShifts(tensorCore, P(x), product.RowShifts, m, inner, inner, contiguous: true, 1, 0UL);
            StoredLineShifts(w, product.ColumnShifts, transposed ? inner : outputs, transposed);
            RunStoredTensor(w, product, StoredTensorTile(w, product, P(y)), P(y));
            Interlocked.Increment(ref TensorCoreLaunches);
        }
        finally
        {
            shifts.Release();
        }

        return true;
    }

    // A product of the tensor cores over stored rows but for its output: x [Rows, Inner] and W's sizes, how its splits are keyed
    // (`SplitsOf`, TensorSplits' variant), and in float16 the shifts of x's rows and W's columns.
    private readonly record struct StoredTensorCall(ulong X, int Rows, int Outputs, int Inner, float Beta, bool Transposed, bool Half, int SplitsOf,
        ulong RowShifts = 0, ulong ColumnShifts = 0);

    // A choice of StoredTensorTile: the tile's rows, and in bit 0 whether the input is rounded once before the product.
    private const int RoundedOnce = 1;

    private static StoredKernel TensorKernel(in StoredOperand w, in StoredTensorCall call, int choice)
    {
        var (whole, width) = w.Tiled(call.Transposed ? PtxKernels.TensorTile : 0);
        return new StoredKernel(call.Half ? call.Transposed ? StoredKernelKind.TensorHalfTransposed : StoredKernelKind.TensorHalf
            : call.Transposed ? StoredKernelKind.TensorTransposed : StoredKernelKind.Tensor, w.Format.Program.Signature, w.Shape, w.Skewed, Rows: choice & ~RoundedOnce, Whole: whole, Width: width,
            Panels: (choice & RoundedOnce) != 0);
    }

    // The rows of the product's tiles, and whether the input is rounded once before it. A block decodes the weights of its tile once
    // whatever its rows, and reading them is most of what the product costs beside the multiplication itself: the taller the
    // tile, the less of it, while a tile past the rows there are leaves threads idle. The input is read by every column of
    // tiles: rounded and laid out in their order first, each reads half the bytes, and a pass over the input more is what that
    // costs. Measured per program and shape among those that differ for this many rows.
    private int StoredTensorTile(in StoredOperand w, in StoredTensorCall call, ulong y)
    {
        const int Tile = PtxKernels.TensorTile, Tall = PtxKernels.TallTile, Short = Tile / 2;
        bool tall = _limits.MaxThreadsPerBlock >= PtxKernels.TensorThreadsOf(Tall) && Math.Max(_limits.SharedPerBlock, _limits.SharedPerBlockOptin) >= PtxKernels.TallShared;
        bool rounds = !call.Half && TensorKernel("round_panels_bf16") is not null;
        if (StoredTensorCut is { } asked)
        {
            return (asked.Rows <= Short ? Short : asked.Rows <= Tile || !tall ? Tile : Tall) | (rounds && asked.Once > 0 ? RoundedOnce : 0);
        }

        // Before measuring: the tile the rows fill, or the tallest, the input rounded once where more than one column of tiles reads it.
        int m = call.Rows, height = m <= Short ? Short : m <= Tile || !tall ? Tile : Tall, once = rounds && call.Outputs > Tile ? RoundedOnce : 0, formula = height | once;
        bool shorter = m <= Tall && (m + Short - 1) / Short % 2 == 1;               // half of the last 128 rows would be empty
        Span<int> candidates = [formula, 0, 0, 0];
        int found = 1;
        foreach (int rows in (ReadOnlySpan<int>)[Short, Tile, Tall])
        {
            if (rows != height && (rows == Tile || rows == Short && shorter || rows == Tall && tall && m > Tile))
            {
                candidates[found++] = rows | once;
            }
        }

        if (rounds)
        {
            candidates[found++] = formula ^ RoundedOnce;
        }

        if (found == 1)
        {
            return formula;
        }

        candidates = candidates[..found];
        var key = new TuneKey(TuneOp.StoredTensorRows, w.Format.Identity, TuneSizes.Class(m), call.Outputs, call.Inner, w.Shape.Identity,
            (call.Transposed ? 1 : 0) + (call.Half ? 2 : 0) + (shorter ? 4 : 0));
        return TryTuned(key, candidates, formula, out int chosen) ? chosen : MeasureStoredTensorTile(key, candidates.ToArray(), formula, w, call, y);
    }

    // Into y itself (the launch after writes it again), or where the product adds to it into scratch memory; the formula's rows
    // when there is no room for that. The formula's tile runs first, so the splits every tile then takes are the ones that suit it.
    private int MeasureStoredTensorTile(TuneKey key, int[] candidates, int formula, StoredOperand w, StoredTensorCall call, ulong y)
    {
        if (!StoredCandidates(key, w.Format, TensorKernel(w, call, formula), [.. candidates.Select(t => TensorKernel(w, call, t))]))
        {
            return formula;
        }

        if (call.Beta == 0f)
        {
            return Tune(key, candidates, formula, t => RunStoredTensor(w, call, t, y));
        }

        int chosen = formula;
        WithScratch((long)call.Rows * call.Outputs, scratch => chosen = Tune(key, candidates, formula, t => RunStoredTensor(w, call, t, scratch)));
        return chosen;
    }

    // y = beta · y + x · W as `choice` says, x rounded first where it is to be.
    private void RunStoredTensor(StoredOperand w, StoredTensorCall call, int choice, ulong y)
    {
        if ((choice & RoundedOnce) == 0)
        {
            LaunchStoredTensor(w, call, choice, y);
            return;
        }

        var (panels, owned) = RoundedPanels(call.X, call.Rows, call.Inner);
        try
        {
            LaunchStoredTensor(w, call with { X = P(panels) }, choice, y);
        }
        finally
        {
            if (owned)
            {
                panels.Release();
            }
        }
    }

    // Operands rounded to bfloat16 panels, kept while a ReuseQuantizedOperands scope is open (on the thread that opened it).
    [ThreadStatic]
    private static Dictionary<(ulong Address, int Rows, int K), Storage>? t_rounded;

    // x [rows, k] as round_panels_bf16 writes it (or the kept copy): Owned = the caller releases it.
    private (Storage Panels, bool Owned) RoundedPanels(ulong x, int rows, int k)
    {
        if (t_rounded is { } open && open.TryGetValue((x, rows, k), out var kept))
        {
            return (kept, false);
        }

        var panels = Allocate(checked((k + PtxKernels.TensorK - 1) / PtxKernels.TensorK * PtxKernels.TensorK / 2 * rows), zeroed: false);
        Launch(TensorKernel("round_panels_bf16")!.Value, (uint)((rows + 7) / 8), (uint)((k + 255) / 256), 1, 256, 1, x, P(panels), U(rows), U(k));
        return (panels, t_rounded?.TryAdd((x, rows, k), panels) != true);
    }

    // In tiles of the choice's rows, as many launches as the grid's height asks for.
    private void LaunchStoredTensor(StoredOperand w, StoredTensorCall call, int choice, ulong y)
    {
        const int Tile = PtxKernels.TensorTile;
        var kernel = TensorKernel(w, call, choice);
        int tile = kernel.Rows, rowBytes = kernel.Panels ? 2 * PtxKernels.TensorK : call.Inner * sizeof(float), leading = kernel.Panels ? call.Rows : call.Inner;
        IntPtr function = StoredFunction(kernel, w.Format);
        uint shared = (uint)AtLaunch(kernel);
        int columnTiles = (call.Outputs + Tile - 1) / Tile, most = Math.Max(1, _limits.MaxGridY > 0 ? _limits.MaxGridY : 65535) * tile;
        for (int row = 0; row < call.Rows; row += most)
        {
            int count = Math.Min(most, call.Rows - row);
            ulong from = call.X + (ulong)row * (ulong)rowBytes, to = y + (ulong)row * (ulong)call.Outputs * sizeof(float);
            void Run(int splits, ulong target)
            {
                Span<ulong> stored = stackalloc ulong[StoredOperandArguments];
                StoredArguments(stored, w);
                ReadOnlySpan<ulong> args = [from, stored[0], target, U(count), U(call.Outputs), U(call.Inner), F(call.Beta), 0UL, 0UL, 0UL, 0UL, U(leading), 0UL, U(call.Outputs), 0UL,
                    call.RowShifts, call.ColumnShifts, stored[1], stored[2], stored[3], stored[4], stored[5]];
                Span<ulong> plain = stackalloc ulong[args.Length - 2];
                if (!call.Half)
                {
                    args[..15].CopyTo(plain);
                    args[17..].CopyTo(plain[15..]);
                    args = plain;
                }

                t_sharedBytes = shared;
                LaunchTensor(function, columnTiles, (count + tile - 1) / tile, tile, splits, (uint)splits, args);
            }

            Run(TensorSplits(count, call.Outputs, call.Inner, call.Beta, to, call.Outputs, call.SplitsOf, Run), to);
        }
    }

    // The shift of each of the n stored rows, or of each of their k columns (the lines of W the float16 product scales).
    private void StoredLineShifts(in StoredOperand w, ulong shifts, int n, bool columns)
    {
        var (whole, width) = w.Tiled();
        Span<ulong> args = stackalloc ulong[3 + StoredOperandArguments];
        (args[0], args[1], args[2]) = (shifts, U(n), U(w.K));
        StoredArguments(args[3..], w);
        Launch(StoredFunction(new StoredKernel(columns ? StoredKernelKind.ColumnShifts : StoredKernelKind.RowShifts, w.Format.Program.Signature, w.Shape, w.Skewed, Whole: whole, Width: width), w.Format),
            (uint)(((columns ? w.K : n) + 31) / 32), 1, 1, PtxKernels.StoredRowThreads, 1, args);
    }

    // The fp8 product: its kernel reads both operands as bytes with a scale a line, so the weights are decoded and rounded a
    // slice of outputs at a time (never the whole matrix), each slice a product of its own over the same rounded x: enough
    // outputs that its tiles give every multiprocessor a block, and no more than stay in the L2 cache. What it gives is the
    // float32 weights' fp8 product: a scale belongs to one output.
    private void StoredEightBit(in StoredOperand w, Storage x, Storage y, int m, int outputs, int inner, bool transposed, float beta)
    {
        const int Tile = PtxKernels.TensorTile;
        int padded = PtxKernels.EightBitPaddedK(inner);
        long cache = _limits.L2Bytes > 0 ? _limits.L2Bytes : (long)Math.Max(1, _multiprocessors) * _limits.SharedPerBlock;
        int rowTiles = (m + Tile - 1) / Tile, filling = (Math.Max(1, _multiprocessors) + rowTiles - 1) / rowTiles;
        int slice = (int)Math.Min(Math.Min(filling, (outputs + Tile - 1) / Tile), Math.Max(1, cache / ((long)Tile * (sizeof(float) * inner + padded)))) * Tile;
        var (rounded, scales, owned) = Quantized(true, P(x), inner, byRows: true, m, inner, padded);
        Storage? floats = null, bytes = null, lines = null;
        try
        {
            floats = Allocate(checked(slice * inner), zeroed: false);
            bytes = Allocate(checked(slice * (padded / 4)), zeroed: false);
            lines = Allocate(slice, zeroed: false);
            IntPtr product = TensorKernel(PtxKernels.EightBitKernel(true, GemmEpilogue.None))!.Value;
            for (int first = 0; first < outputs; first += slice)
            {
                int count = Math.Min(slice, outputs - first);
                if (transposed)
                {
                    StoredExpanded(w, P(floats), inner, first, count);
                }
                else
                {
                    StoredRowsWidened(w, null, P(floats), count, inner, outputs, first: first);
                }

                QuantizeOperand(true, P(floats), inner, byRows: true, bytes, lines, count, inner, padded);
                t_sharedBytes = PtxKernels.EightBitShared;
                Launch(product, (uint)((count + Tile - 1) / Tile), (uint)rowTiles, 1, PtxKernels.TensorThreads, 1,
                    P(rounded), P(bytes), P(y) + (ulong)first * sizeof(float), U(m), U(count), U(padded), F(beta), P(scales), P(lines), 0UL, U(padded), U(padded), U(outputs), 0UL);
                Interlocked.Increment(ref TensorCoreLaunches);
            }
        }
        finally
        {
            floats?.Release();
            bytes?.Release();
            lines?.Release();
            if (owned)
            {
                rounded.Release();
                scales.Release();
            }
        }
    }

    // The tiled product: a tile's rows and columns (rows << 16 | columns), measured per program and shape where the product
    // is large enough for the choice to matter. Every tile adds the terms in the same order, so results never depend on it.
    private void StoredTiles(in StoredOperand w, Storage x, Storage y, int m, int n, bool transposed)
    {
        if (StoredTensor(w, x, y, m, n, transposed))
        {
            return;
        }

        int outputs = transposed ? w.K : n, inner = transposed ? n : w.K;
        int rows = Math.Clamp((int)BitOperations.RoundUpToPowerOf2((uint)m), 16, 128), columns = Math.Clamp((int)BitOperations.RoundUpToPowerOf2((uint)outputs), 32, 128);
        // Before measuring: the largest tile that gives every multiprocessor a block.
        while ((long)((m + rows - 1) / rows) * ((outputs + columns - 1) / columns) < _multiprocessors && (rows > 16 || columns > 32))
        {
            if (rows >= columns && rows > 16)
            {
                rows /= 2;
            }
            else
            {
                columns /= 2;
            }
        }

        int tile = rows << 16 | columns;
        if (StoredTileCut is { } cut)
        {
            tile = Math.Clamp((int)BitOperations.RoundUpToPowerOf2((uint)Math.Max(1, cut.Rows)), 16, 128) << 16 | Math.Clamp((int)BitOperations.RoundUpToPowerOf2((uint)Math.Max(1, cut.Columns)), 32, 128);
        }
        else if ((long)m * outputs >= (long)Math.Max(1, _limits.Multiprocessors) * _limits.MaxThreadsPerMultiprocessor)
        {
            // (With fewer outputs than the device holds threads at once, the formula's tile: every cut leaves some idle.)
            // The formula's tile and those a step from it: each candidate is a kernel to compile, and the best lies near.
            Span<int> candidates = stackalloc int[5];
            int found = 0;
            candidates[found++] = tile;
            foreach (var (r, c) in (ReadOnlySpan<(int, int)>)[(rows / 2, columns), (rows, columns / 2), (rows * 2, columns), (rows, columns * 2)])
            {
                if (r is >= 16 and <= 128 && c is >= 32 and <= 128 && (r <= rows || rows < m) && (c <= columns || columns < outputs))
                {
                    candidates[found++] = r << 16 | c;
                }
            }

            candidates = candidates[..found];
            var key = new TuneKey(TuneOp.StoredTile, w.Format.Identity, TuneSizes.Class(m), n, w.K, w.Shape.Identity, transposed ? 1 : 0);
            if (!TryTuned(key, candidates, tile, out int chosen))
            {
                chosen = MeasureStoredTile(key, candidates.ToArray(), tile, w, x, y, m, n, transposed);
            }

            tile = chosen;
        }

        LaunchStoredTile(w, x, P(y), m, n, tile, transposed);
    }

    // Into y itself (the launch after writes it again), or where the product adds to it into scratch memory; the formula's
    // tile when there is no room for that.
    private int MeasureStoredTile(TuneKey key, int[] candidates, int formula, StoredOperand w, Storage x, Storage y, int m, int n, bool transposed)
    {
        if (!StoredCandidates(key, w.Format, TileKernel(w, formula, transposed), [.. candidates.Select(t => TileKernel(w, t, transposed))]))
        {
            return formula;
        }

        if (!transposed)
        {
            return Tune(key, candidates, formula, t => LaunchStoredTile(w, x, P(y), m, n, t, false));
        }

        int chosen = formula;
        WithScratch((long)m * w.K, scratch => chosen = Tune(key, candidates, formula, t => LaunchStoredTile(w, x, scratch, m, n, t, true)));
        return chosen;
    }

    private static StoredKernel TileKernel(in StoredOperand w, int tile, bool transposed)
    {
        var (whole, width) = w.Tiled(transposed ? tile & 0xFFFF : 0);
        return new(transposed ? StoredKernelKind.TileTransposed : StoredKernelKind.Tile, w.Format.Program.Signature, w.Shape, w.Skewed, Rows: tile >> 16, Columns: tile & 0xFFFF,
            Whole: whole, Width: width);
    }

    private void LaunchStoredTile(in StoredOperand w, Storage x, ulong y, int m, int n, int tile, bool transposed)
    {
        int rows = tile >> 16, columns = tile & 0xFFFF, outputs = transposed ? w.K : n, inner = transposed ? n : w.K;
        IntPtr function = StoredFunction(TileKernel(w, tile, transposed), w.Format);
        int most = Math.Max(1, _limits.MaxGridY > 0 ? _limits.MaxGridY : 65535) * rows;
        Span<ulong> args = stackalloc ulong[5 + StoredOperandArguments];
        StoredArguments(args[5..], w);
        args[3] = U(n);
        args[4] = U(w.K);
        for (int row = 0; row < m; row += most)
        {
            int count = Math.Min(most, m - row);
            args[0] = P(x) + (ulong)row * (ulong)inner * sizeof(float);
            args[1] = y + (ulong)row * (ulong)outputs * sizeof(float);
            args[2] = U(count);
            Launch(function, (uint)((outputs + columns - 1) / columns), (uint)((count + rows - 1) / rows), 1, PtxKernels.StoredTileThreads, 1, args);
        }
    }

    public override void ExpandStoredKernel(Storage weight, Storage? scales, Storage? zeros, Storage w, int n, int k, StoredScales layout)
    {
        if (StoredFormat.Of(weight.ElementType) is not { } format)
        {
            base.ExpandStoredKernel(weight, scales, zeros, w, n, k, layout);
            return;
        }

        if (n == 0 || k == 0)
        {
            return;
        }

        StoredExpanded(new StoredOperand(format, weight, scales, zeros, layout, k), P(w), n, 0, k);
    }

    // w [count, n]: the values first (a multiple of 32) to first + count of each of the n stored rows, a row of w for each.
    private void StoredExpanded(in StoredOperand stored, ulong w, int n, int first, int count)
    {
        Span<ulong> args = stackalloc ulong[5 + StoredOperandArguments];
        (args[0], args[1], args[2], args[3], args[4]) = (w, U(n), U(stored.K), U(first), U(count));
        StoredArguments(args[5..], stored);
        var (whole, words) = stored.Tiled();
        Launch(StoredFunction(new StoredKernel(StoredKernelKind.Expand, stored.Format.Program.Signature, stored.Shape, stored.Skewed, Whole: whole, Width: words), stored.Format),
            (uint)((n + 31) / 32), (uint)((count + PtxKernels.StoredRowValues - 1) / PtxKernels.StoredRowValues), 1, PtxKernels.StoredRowThreads, 1, args);
    }

    public override void StoredGatherKernel(Storage weight, Storage? scales, Storage? zeros, Storage indices, Storage y, int count, int dim, int vocabulary, StoredScales layout)
    {
        if (StoredFormat.Of(weight.ElementType) is not { } format)
        {
            base.StoredGatherKernel(weight, scales, zeros, indices, y, count, dim, vocabulary, layout);
            return;
        }

        StoredRowsWidened(new StoredOperand(format, weight, scales, zeros, layout, dim), indices, P(y), count, dim, vocabulary);
    }

    public override void KeyValueExpandStoredKernel(Storage cache, Storage y, int rows, int dim, ElementType type)
    {
        if (StoredFormat.Of(type) is not { } format)
        {
            base.KeyValueExpandStoredKernel(cache, y, rows, dim, type);
            return;
        }

        StoredRowsWidened(new StoredOperand(format, cache, null, null, default, type.RowValues(dim)), null, P(y), rows, dim, rows, (long)type.RowWords(dim) * sizeof(float));
    }

    // y [count, length] = the first `length` values of `count` stored rows from row `first`, or of the rows `indices` names.
    // `rowBytes`: a cached row's, padded to whole words; else the row's own.
    private void StoredRowsWidened(in StoredOperand w, Storage? indices, ulong y, int count, int length, int stored, long rowBytes = 0, int first = 0)
    {
        if (count == 0 || length == 0)
        {
            return;
        }

        Span<ulong> args = stackalloc ulong[7 + StoredOperandArguments];
        args[0] = indices is null ? 0UL : P(indices);
        args[1] = y;
        args[2] = U(count);
        args[3] = U(length);
        args[4] = U(w.K);
        args[5] = U(stored - 1);
        args[6] = U(first);
        StoredArguments(args[7..], w);
        if (rowBytes > 0)
        {
            args[8] = (ulong)rowBytes;
        }

        var (whole, words) = rowBytes > 0 ? (0, 1) : w.Tiled();
        int width = y % 16 == 0 && length % 4 == 0 ? 4 : y % 8 == 0 && length % 2 == 0 ? 2 : 1;
        var kernel = new StoredKernel(indices is null ? StoredKernelKind.Rows : StoredKernelKind.Gather, w.Format.Program.Signature, w.Shape, rowBytes == 0 && w.Skewed,
            Columns: width, Whole: whole, Width: words);
        Launch(StoredFunction(kernel, w.Format), (uint)((count + 31) / 32), (uint)((length + PtxKernels.StoredRowValues - 1) / PtxKernels.StoredRowValues), 1, PtxKernels.StoredRowThreads, 1, args);
    }

    public override void KeyValueWriteStoredKernel(Storage source, Storage cache, Storage position, int heads, int steps, int capacity, int dim, ElementType type)
    {
        if (type.Encoder is not { } encoder || StoredFormat.Of(type) is not { } format)
        {
            base.KeyValueWriteStoredKernel(source, cache, position, heads, steps, capacity, dim, type);
            return;
        }

        if (heads == 0 || steps == 0 || dim == 0)
        {
            return;
        }

        // The fewest blocks that end on a word: a thread writes whole words, never a part of one another thread writes too.
        int joined = 4 / (int)BigInteger.GreatestCommonDivisor(encoder.BlockBytes, 4);
        var whole = encoder.Join(joined);
        int padded = type.RowValues(dim), groups = (padded + whole.BlockValues - 1) / whole.BlockValues;
        long threads = (long)heads * steps * groups;
        Launch(StoredFunction(new StoredKernel(StoredKernelKind.Write, whole.Signature, default, false), format, whole),
            (uint)((threads + PtxKernels.StoredTileThreads - 1) / PtxKernels.StoredTileThreads), 1, 1, PtxKernels.StoredTileThreads, 1,
            P(source), P(cache), P(position), U(heads), U(steps), U(capacity), U(dim), U(type.RowWords(dim)), U(groups), U(checked((int)type.ByteCount(padded))));
    }

    // The rows of an expert a warp takes at a time at most: a sum, where the row's inputs lie (two) and its place in the
    // output for each, beside a unit's values, four rows' inputs under way and as many registers for finding them.
    internal static int StoredExpertRows { get; set; } = PtxKernels.RowsWithin(each: 4, besides: 5 * StoredFormat.Unit);

    /// <summary>
    /// Whether the experts' product over stored weights reads a row a whole stretch at a time (PtxKernels.ExpertStretch) or a
    /// unit of 32 values at a time, instead of the measured choice. IDRAK_CUDA_STORED_EXPERTS sets it at start (stretch or
    /// unit). Results never depend on it.
    /// </summary>
    internal static bool? StoredExpertStretches { get; set; } = Environment.GetEnvironmentVariable("IDRAK_CUDA_STORED_EXPERTS")?.Trim().ToLowerInvariant() switch
    {
        "stretch" => true,
        "unit" => false,
        _ => null,
    };

    public override void ExpertStoredMatMulKernel(Storage x, Storage offsets, ReadOnlySpan<(Storage Weight, Storage? Scales, Storage? Zeros, Storage? Bias)> experts, Storage y,
        int rows, int k, int n, StoredScales layout)
    {
        foreach (var expert in experts)
        {
            if (StoredFormat.Of(expert.Weight.ElementType) is null)
            {
                base.ExpertStoredMatMulKernel(x, offsets, experts, y, rows, k, n, layout);
                return;
            }
        }

        if (rows == 0 || n == 0 || experts.Length == 0)
        {
            return;
        }

        ulong input = P(x);
        ulong[] addresses = ArrayPool<ulong>.Shared.Rent(PtxKernels.ExpertAddresses * experts.Length);
        try
        {
            for (int first = 0; first < experts.Length;)
            {
                // A launch's experts are stored alike: one type, scales and zero points in each or in none.
                var alike = experts[first];
                var w = new StoredOperand(StoredFormat.Of(alike.Weight.ElementType)!, alike.Weight, alike.Scales, alike.Zeros, layout, k);
                int count = 0, words = 4;
                while (first + count < experts.Length && experts[first + count] is var (weight, scales, zeros, bias) && ReferenceEquals(weight.ElementType, alike.Weight.ElementType)
                    && scales is null == alike.Scales is null && zeros is null == alike.Zeros is null)
                {
                    ulong at = P(weight);
                    words = Math.Min(words, w.WidthAt(at));
                    (addresses[4 * count], addresses[4 * count + 1], addresses[4 * count + 2], addresses[4 * count + 3]) =
                        (at, scales is null ? 0UL : P(scales), zeros is null ? 0UL : P(zeros), bias is null ? 0UL : P(bias));
                    count++;
                }

                StoredExpertRun(w, input, offsets, y, first, addresses, count, rows, n, ExpertCut(input, rows, k, experts.Length, StoredExpertRows), words);
                first += count;
            }
        }
        finally
        {
            ArrayPool<ulong>.Shared.Return(addresses);
        }
    }

    // One launch over `count` experts stored as `w` is, from the `first`, on the kernel that reads a stretch of a row at a time
    // or the one that reads a unit: a stretch waits for memory a fraction as often, which a few experts' rows (too few warps to
    // fill the device) gain by; warps enough to fill it wait beside one another anyway. Measured per program and shape.
    private void StoredExpertRun(StoredOperand w, ulong input, Storage offsets, Storage y, int first, ulong[] addresses, int count, int rows, int n, (int Together, int Width) cut, int words)
    {
        int k = w.K, stretch = PtxKernels.ExpertStretch(w.Format, k), whole = w.Tiled().Whole;
        var unit = new StoredKernel(StoredKernelKind.Experts, w.Format.Program.Signature, w.Shape, w.Skewed, Rows: cut.Together, Columns: cut.Width, Whole: whole,
            Width: whole > 0 ? words : 1);                                   // a row checked value by value loads word by word
        var stretches = unit with { Stretch = stretch, Tail = stretch > 0 && k % stretch != 0, Whole = 0, Width = words };
        int walk = stretch == 0 ? 0 : 1;
        if (stretch > 0 && StoredExpertStretches is { } given)
        {
            walk = given ? 1 : 0;
        }
        else if (stretch > 0)
        {
            // The rows' class a power of two: a prompt's rows an expert follow its length, and the choice only how full the device is.
            var key = new TuneKey(TuneOp.StoredExperts, w.Format.Identity, cut.Together, n, k, (int)BitOperations.RoundUpToPowerOf2((uint)rows), w.Shape.Identity);
            if (!TryTuned(key, [1, 0], fallback: 1, out walk) && StoredCandidates(key, w.Format, stretches, [stretches, unit]))
            {
                walk = MeasureExpertWalk(key, w, stretches, unit, input, offsets, y, first, addresses, count, rows, n, cut.Together);
            }
        }

        LaunchExperts(StoredFunction(walk > 0 ? stretches : unit, w.Format), input, offsets, y, first, addresses.AsSpan(0, PtxKernels.ExpertAddresses * count), rows, k, n, cut.Together,
            (ulong)w.RowBytes, w.Layout);
    }

    // The faster walk of these experts' rows on this device. Apart from the launch: its closure is made only when measuring.
    private int MeasureExpertWalk(TuneKey key, StoredOperand w, StoredKernel stretches, StoredKernel unit, ulong input, Storage offsets, Storage y, int first, ulong[] addresses, int count,
        int rows, int n, int together)
    {
        return Tune(key, [1, 0], 1, choice => Run(choice), cold: true, ready: choice => Run(choice, blocks: 1));

        void Run(int choice, int blocks = int.MaxValue) => LaunchExperts(StoredFunction(choice > 0 ? stretches : unit, w.Format), input, offsets, y, first,
            addresses.AsSpan(0, PtxKernels.ExpertAddresses * count), rows, w.K, n, together, (ulong)w.RowBytes, w.Layout, blocks);
    }

    // How experts' products are cut: as many of an expert's rows a warp as an expert has when they share the rows evenly (the
    // host never learns the counts), `most` at most, and the words a load of x takes.
    private static (int Together, int Width) ExpertCut(ulong x, int rows, int k, int experts, int most) =>
        ((int)Math.Clamp(BitOperations.RoundUpToPowerOf2((uint)Math.Max(1, rows / experts)), 1, most),
            x % 16 == 0 && k % 4 == 0 ? 4 : x % 8 == 0 && k % 2 == 0 ? 2 : 1);

    // The tables of experts' addresses the launches read (AddressTables).
    private AddressTables? _expertTables;

    internal AddressTables ExpertTables => _expertTables ?? Interlocked.CompareExchange(ref _expertTables, new AddressTables(this), null) ?? _expertTables;

    // One launch over the experts from `first` whose addresses are given: a warp for each 32 outputs of each `together` rows;
    // the first `blocks` of the launch's blocks at most (a measurement's short run).
    private void LaunchExperts(IntPtr kernel, ulong x, Storage offsets, Storage y, int first, ReadOnlySpan<ulong> addresses, int rows, int k, int n, int together, ulong rowBytes, StoredScales layout, int blocks = int.MaxValue)
    {
        var table = ExpertTables.Take(addresses, _captureFree is not null && Environment.CurrentManagedThreadId == Volatile.Read(ref _captureThread), LiveGraphs > 0);
        try
        {
            long warps = (long)((n + 31) / 32) * ((rows + together - 1) / together);
            Launch(kernel, (uint)Math.Min((warps * 32 + PtxKernels.StoredExpertThreads - 1) / PtxKernels.StoredExpertThreads, blocks), 1, PtxKernels.StoredExpertThreads, 1,
                x, P(offsets) + (ulong)first * sizeof(int), P(y), P(table), U(rows), U(addresses.Length / PtxKernels.ExpertAddresses), U(k), U(n), rowBytes, U(Math.Max(1, layout.BlockRows)), U(layout.ScaleColumns));
        }
        finally
        {
            table.Release();
        }
    }

    /// <summary>
    /// The experts' products over float32 weights [k, n]: the kernel experts' stored weights run on, made for a type whose
    /// values lie in the k rows of the matrix.
    /// </summary>
    public override void ExpertMatMulKernel(Storage x, Storage offsets, ReadOnlySpan<(Storage Weight, Storage? Bias)> experts, Storage y, int rows, int k, int n)
    {
        if (rows == 0 || n == 0 || experts.Length == 0)
        {
            return;
        }

        ulong[] addresses = ArrayPool<ulong>.Shared.Rent(PtxKernels.ExpertAddresses * experts.Length);
        try
        {
            for (int e = 0; e < experts.Length; e++)
            {
                var (weight, bias) = experts[e];
                (addresses[4 * e], addresses[4 * e + 1], addresses[4 * e + 2], addresses[4 * e + 3]) = (P(weight), 0UL, 0UL, bias is null ? 0UL : P(bias));
            }

            LaunchFloatExperts(x, offsets, y, addresses.AsSpan(0, 4 * experts.Length), rows, k, n, activation: -1);
        }
        finally
        {
            ArrayPool<ulong>.Shared.Return(addresses);
        }
    }

    // The rows of an expert a warp takes at a time through its gate and up weights: as StoredExpertRows, with two sums a row.
    internal static int GatedExpertRows { get; set; } = PtxKernels.RowsWithin(each: 5, besides: 5 * StoredFormat.Unit);

    /// <summary>The experts' gated pairs over float32 weights, on the same kernel: it reads the gate's and the up weights' columns side by side.</summary>
    public override void ExpertGatedPairKernel(Storage x, Storage offsets, ReadOnlySpan<(Storage Gate, Storage? GateBias, Storage Up, Storage? UpBias)> experts, Storage hidden,
        int rows, int k, int n, int activation)
    {
        if (activation is < 0 or > 3)
        {
            base.ExpertGatedPairKernel(x, offsets, experts, hidden, rows, k, n, activation);
            return;
        }

        if (rows == 0 || n == 0 || experts.Length == 0)
        {
            return;
        }

        ulong[] addresses = ArrayPool<ulong>.Shared.Rent(PtxKernels.ExpertAddresses * experts.Length);
        try
        {
            for (int e = 0; e < experts.Length; e++)
            {
                var (gate, gateBias, up, upBias) = experts[e];
                (addresses[4 * e], addresses[4 * e + 1], addresses[4 * e + 2], addresses[4 * e + 3]) = (P(gate), P(up), gateBias is null ? 0UL : P(gateBias), upBias is null ? 0UL : P(upBias));
            }

            LaunchFloatExperts(x, offsets, hidden, addresses.AsSpan(0, 4 * experts.Length), rows, k, n, activation);
        }
        finally
        {
            ArrayPool<ulong>.Shared.Return(addresses);
        }
    }

    // One launch over float32 experts at these addresses.
    private void LaunchFloatExperts(Storage x, Storage offsets, Storage y, ReadOnlySpan<ulong> addresses, int rows, int k, int n, int activation)
    {
        var format = StoredFormat.Of(ElementType.Float32)!;
        ulong input = P(x);
        var (together, width) = ExpertCut(input, rows, k, addresses.Length / PtxKernels.ExpertAddresses, activation < 0 ? StoredExpertRows : GatedExpertRows);
        IntPtr kernel = StoredFunction(new StoredKernel(StoredKernelKind.ExpertsAcross, format.Program.Signature, default, false, Rows: together, Columns: width,
            Whole: k % StoredFormat.Unit == 0 ? StoredFormat.Unit : 0, Activation: activation), format);
        LaunchExperts(kernel, input, offsets, y, first: 0, addresses, rows, k, n, together, (ulong)n * sizeof(float), default);
    }

    public override void AttentionStoredKernel(Storage q, Storage keys, Storage values, Storage position, Storage y, int heads, int rowsPerHead,
        int steps, int capacity, int dim, float scale, bool tiled, ElementType type, AttentionVariant variant = default)
    {
        if (StoredFormat.Of(type) is not { } format)
        {
            base.AttentionStoredKernel(q, keys, values, position, y, heads, rowsPerHead, steps, capacity, dim, scale, tiled, type, variant);
            return;
        }

        if (heads == 0 || rowsPerHead == 0 || dim == 0)
        {
            return;
        }

        int words = type.RowWords(dim);
        if (dim >= (WideAttentionFrom ?? 1))
        {
            WideAttention(type, q, keys, values, null, null, position, y, heads, rowsPerHead, steps, capacity, dim, scale, words, tiled, variant);
            return;
        }

        if (tiled && dim <= PtxKernels.FlashMaxDim)
        {
            Launch(StoredFunction(new StoredKernel(StoredKernelKind.AttentionTiled, format.Program.Signature, default, false), format),
                (uint)((rowsPerHead + PtxKernels.FlashTile - 1) / PtxKernels.FlashTile), (uint)heads, 1, 128, 1,
                P(q), P(keys), P(values), P(position), P(y), 0UL, U(rowsPerHead), U(steps), U(capacity), U(dim), F(scale), U(words),
                U(variant.Window), F(variant.Softcap));
            return;
        }

        // Its splits and least chunk are measured as the other caches' are, under the program's own key (a number past theirs).
        IntPtr kernel = StoredFunction(new StoredKernel(StoredKernelKind.AttentionRows, format.Program.Signature, default, false), format);
        DecodeSplit(WindowedTuning(format.Identity & ~15 | 8, variant, capacity),
            new DecodeAttention(2, q, keys, values, null, null, y, rowsPerHead, steps, capacity, dim, scale, words, variant, heads * rowsPerHead, Kernel: kernel), position);
    }
}
