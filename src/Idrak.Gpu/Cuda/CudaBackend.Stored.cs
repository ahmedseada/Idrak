// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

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
        AttentionRows,
        AttentionTiled,
        AttentionWide,
    }

    // A stored kernel: what it does, the program it is made from (its content, never a type's name) and what it is cut to.
    // Whole and Width: PtxKernels.StoredSource's.
    private readonly record struct StoredKernel(StoredKernelKind Kind, string Program, StoredScaleShape Scales, bool Skewed, PtxKernels.StoredFewShape Few = default,
        int Rows = 0, int Columns = 0, int Whole = 0, int Width = 1, PtxKernels.WideAttentionShape Wide = default);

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
            var source = new PtxKernels.StoredSource(format, kernel.Scales, kernel.Skewed, kernel.Whole, kernel.Width);
            string text = kernel.Kind switch
            {
                StoredKernelKind.Few => PtxKernels.StoredFew(source, kernel.Few),
                StoredKernelKind.Tile => PtxKernels.StoredTile(source, kernel.Rows, kernel.Columns, transposed: false),
                StoredKernelKind.TileTransposed => PtxKernels.StoredTile(source, kernel.Rows, kernel.Columns, transposed: true),
                StoredKernelKind.Tensor => PtxKernels.StoredTensor(source, transposed: false),
                StoredKernelKind.TensorTransposed => PtxKernels.StoredTensor(source, transposed: true),
                StoredKernelKind.Rows => PtxKernels.StoredRows(source, gathered: false),
                StoredKernelKind.Gather => PtxKernels.StoredRows(source, gathered: true),
                StoredKernelKind.Expand => PtxKernels.StoredExpand(source),
                StoredKernelKind.Experts => PtxKernels.StoredExperts(source, kernel.Rows, kernel.Columns),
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

            // Its name in profiles and errors: what it does and the program, by content.
            AddSignatures([new(function, (string.Create(CultureInfo.InvariantCulture, $"stored {kernel.Kind} {kernel.Program.AsSpan(0, 8)}"), PtxKernels.ParameterCountsOf(text)[PtxKernels.StoredEntry]))]);
            _storedKernels[kernel] = function;
            Interlocked.Add(ref _storedCompileTicks, System.Diagnostics.Stopwatch.GetTimestamp() - started);
            return function;
        }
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
    private readonly record struct StoredOperand(StoredFormat Format, Storage Weight, Storage? Scales, Storage? Zeros, StoredScales Layout, int K)
    {
        public long RowBytes => (long)Format.Bytes(K);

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

    // The row sums a thread of the few-row stored product keeps at most: with as many inputs in flight, about what the 255
    // registers a thread can name hold.
    private const int StoredSums = 64;

    // The bytes of each stored row a block reads at a time when it reads them together: four lines, so every load is whole
    // lines and the block still fits beside others in a multiprocessor's shared memory.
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

        Span<int> candidates = stackalloc int[8];
        int found = 0;
        for (int chains = most; chains >= Math.Max(4, most / 2); chains /= 2)
        {
            candidates[found++] = chains;
        }

        for (int chains = most; stage > 0 && chains >= 4; chains /= 2)
        {
            candidates[found++] = chains | stage << 8;
        }

        candidates = candidates[..found];
        // Before measuring: read together with a few warps a block, where decoding is a few operations; else each thread the
        // most slices it can.
        int formula = stage > 0 && w.Format.Program.Tables.Count == 0 ? Math.Min(8, most) | stage << 8 : most;
        var key = new TuneKey(TuneOp.StoredFewRows, w.Format.Identity, m, n, w.K, w.Shape.Identity);
        if (!TryTuned(key, candidates, formula, out int chosen))
        {
            var operand = w;
            int[] cuts = candidates.ToArray();
            CompileStored(w.Format, [.. cuts.Select(c => FewKernel(operand, P(x), m, rows, c))]);
            chosen = Tune(key, cuts, formula, c => LaunchStoredFew(operand, x, y, m, n, rows, c), cold: true);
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

    // The product on the bfloat16 tensor cores, where the float32 weights' product takes them (BatchedMatMulKernel's sizes, the
    // precision selected, the device's kernels); false to run it in float32, counted when another reduced precision was asked
    // for. The splits of the inner dimension are measured under the float32 product's own key: whichever runs first settles
    // both, so the two sum in one order and agree bit for bit.
    private bool StoredTensor(StoredOperand w, Storage x, Storage y, int m, int n, bool transposed)
    {
        int outputs = transposed ? w.K : n, inner = transposed ? n : w.K;
        var precision = MixedPrecision.Current;
        if (precision == MatMulPrecision.Float32 || !TensorCoreLarge(m, outputs, inner) && !TensorCoreSkinny(m, outputs, inner))
        {
            return false;
        }

        if (precision != MatMulPrecision.BFloat16 || TensorCoreKernels() is null)
        {
            ReducedPrecision.InFloat32(this, transposed ? Ops.StoredMatMulTransposed : Ops.StoredMatMul, (long)m * inner + (long)inner * outputs);
            return false;
        }

        var (whole, width) = w.Tiled(transposed ? PtxKernels.TensorTile : 0);
        var function = StoredFunction(new StoredKernel(transposed ? StoredKernelKind.TensorTransposed : StoredKernelKind.Tensor, w.Format.Program.Signature, w.Shape, w.Skewed,
            Whole: whole, Width: width), w.Format);
        int columnTiles = (outputs + PtxKernels.TensorTile - 1) / PtxKernels.TensorTile, most = Math.Max(1, _limits.MaxGridY > 0 ? _limits.MaxGridY : 65535) * PtxKernels.TensorTile;
        float beta = transposed ? 1f : 0f;
        for (int row = 0; row < m; row += most)
        {
            int count = Math.Min(most, m - row);
            ulong from = P(x) + (ulong)row * (ulong)inner * sizeof(float), to = P(y) + (ulong)row * (ulong)outputs * sizeof(float);
            void Run(int splits, ulong target)
            {
                Span<ulong> stored = stackalloc ulong[StoredOperandArguments];
                StoredArguments(stored, w);
                LaunchTensor(function, columnTiles, (count + PtxKernels.TensorTile - 1) / PtxKernels.TensorTile, PtxKernels.TensorTile, splits, (uint)splits, from, stored[0], target,
                    U(count), U(outputs), U(inner), F(beta), 0UL, 0UL, 0UL, 0UL, U(inner), 0UL, U(outputs), 0UL, stored[1], stored[2], stored[3], stored[4], stored[5]);
            }

            Run(TensorSplits(count, outputs, inner, beta, to, outputs, transposed && !PretransposeForTensorCores ? 1 : 0, Run), to);
            Interlocked.Increment(ref TensorCoreLaunches);
        }

        return true;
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
        else if ((long)m * outputs * inner >= StoredTileMeasured)
        {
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

    // Below this many multiply-adds a tiled product takes the formula's tile: the measurement would cost more than it saves.
    private const long StoredTileMeasured = 1L << 24;

    // Into y itself (the launch after writes it again), or where the product adds to it into scratch memory; the formula's
    // tile when there is no room for that.
    private int MeasureStoredTile(TuneKey key, int[] candidates, int formula, StoredOperand w, Storage x, Storage y, int m, int n, bool transposed)
    {
        CompileStored(w.Format, [.. candidates.Select(t => TileKernel(w, t, transposed))]);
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

        var stored = new StoredOperand(format, weight, scales, zeros, layout, k);
        Span<ulong> args = stackalloc ulong[3 + StoredOperandArguments];
        args[0] = P(w);
        args[1] = U(n);
        args[2] = U(k);
        StoredArguments(args[3..], stored);
        Launch(StoredFunction(new StoredKernel(StoredKernelKind.Expand, format.Program.Signature, stored.Shape, stored.Skewed), format),
            (uint)((n + 31) / 32), (uint)((k + StoredTileThreadValues - 1) / StoredTileThreadValues), 1, PtxKernels.StoredTileThreads, 1, args);
    }

    // Values of a row a block of the row kernels takes: 32 a warp, eight warps.
    private const int StoredTileThreadValues = 256;

    public override void StoredGatherKernel(Storage weight, Storage? scales, Storage? zeros, Storage indices, Storage y, int count, int dim, int vocabulary, StoredScales layout)
    {
        if (StoredFormat.Of(weight.ElementType) is not { } format)
        {
            base.StoredGatherKernel(weight, scales, zeros, indices, y, count, dim, vocabulary, layout);
            return;
        }

        StoredRowsWidened(new StoredOperand(format, weight, scales, zeros, layout, dim), indices, y, count, dim, vocabulary);
    }

    public override void KeyValueExpandStoredKernel(Storage cache, Storage y, int rows, int dim, ElementType type)
    {
        if (StoredFormat.Of(type) is not { } format)
        {
            base.KeyValueExpandStoredKernel(cache, y, rows, dim, type);
            return;
        }

        StoredRowsWidened(new StoredOperand(format, cache, null, null, default, type.RowValues(dim)), null, y, rows, dim, rows, (long)type.RowWords(dim) * sizeof(float));
    }

    // y [count, length] = the first `length` values of `count` stored rows, or of the rows `indices` names. `rowBytes`: a
    // cached row's, padded to whole words; else the row's own.
    private void StoredRowsWidened(in StoredOperand w, Storage? indices, Storage y, int count, int length, int stored, long rowBytes = 0)
    {
        if (count == 0 || length == 0)
        {
            return;
        }

        Span<ulong> args = stackalloc ulong[6 + StoredOperandArguments];
        args[0] = indices is null ? 0UL : P(indices);
        args[1] = P(y);
        args[2] = U(count);
        args[3] = U(length);
        args[4] = U(w.K);
        args[5] = U(stored - 1);
        StoredArguments(args[6..], w);
        if (rowBytes > 0)
        {
            args[7] = (ulong)rowBytes;
        }

        var kernel = new StoredKernel(indices is null ? StoredKernelKind.Rows : StoredKernelKind.Gather, w.Format.Program.Signature, w.Shape, rowBytes == 0 && w.Skewed);
        Launch(StoredFunction(kernel, w.Format), (uint)((count + 31) / 32), (uint)((length + StoredTileThreadValues - 1) / StoredTileThreadValues), 1, PtxKernels.StoredTileThreads, 1, args);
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

    // The rows of an expert a warp takes at a time at most: past them its sums and inputs crowd a thread's registers.
    private const int StoredExpertRows = 8;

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

        // As many of an expert's rows a warp as an expert has when they share the rows evenly: the host never learns the counts.
        int together = (int)Math.Clamp(BitOperations.RoundUpToPowerOf2((uint)Math.Max(1, rows / experts.Length)), 1, StoredExpertRows);
        ulong input = P(x);
        int width = input % 16 == 0 && k % 4 == 0 ? 4 : input % 8 == 0 && k % 2 == 0 ? 2 : 1;
        long resident = Math.Max(1L, (long)_limits.Multiprocessors * _limits.MaxThreadsPerMultiprocessor / PtxKernels.StoredExpertThreads);
        Span<ulong> args = stackalloc ulong[10 + 4 * PtxKernels.ExpertsPerLaunch];
        for (int first = 0; first < experts.Length;)
        {
            // A launch's experts are stored alike: one type, scales and zero points in each or in none.
            var alike = experts[first];
            int count = 1;
            while (first + count < experts.Length && count < PtxKernels.ExpertsPerLaunch && experts[first + count] is var next && ReferenceEquals(next.Weight.ElementType, alike.Weight.ElementType)
                && next.Scales is null == alike.Scales is null && next.Zeros is null == alike.Zeros is null)
            {
                count++;
            }

            var w = new StoredOperand(StoredFormat.Of(alike.Weight.ElementType)!, alike.Weight, alike.Scales, alike.Zeros, layout, k);
            args.Clear();
            (args[0], args[1], args[2], args[3], args[4], args[5], args[6]) = (input, P(offsets), P(y), U(first), U(count), U(k), U(n));
            (args[7], args[8], args[9]) = ((ulong)w.RowBytes, U(Math.Max(1, layout.BlockRows)), U(layout.ScaleColumns));
            var (whole, words) = w.Tiled();
            for (int j = 0; j < count; j++)
            {
                var (weight, scales, zeros, bias) = experts[first + j];
                words = Math.Min(words, w.WidthAt(P(weight)));
                (args[10 + 4 * j], args[11 + 4 * j], args[12 + 4 * j], args[13 + 4 * j]) =
                    (P(weight), scales is null ? 0UL : P(scales), zeros is null ? 0UL : P(zeros), bias is null ? 0UL : P(bias));
            }

            // A warp for each 32 outputs of each group of rows there can be, within what the device holds at once.
            long warps = (long)((n + 31) / 32) * ((rows + together - 1) / together + count);
            Launch(StoredFunction(new StoredKernel(StoredKernelKind.Experts, w.Format.Program.Signature, w.Shape, w.Skewed, Rows: together, Columns: width, Whole: whole, Width: words), w.Format),
                (uint)Math.Clamp((warps * 32 + PtxKernels.StoredExpertThreads - 1) / PtxKernels.StoredExpertThreads, 1, Math.Min(resident, int.MaxValue)), 1,
                PtxKernels.StoredExpertThreads, 1, args);
            first += count;
        }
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
        if (dim >= WideAttentionFrom)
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
