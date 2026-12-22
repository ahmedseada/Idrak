// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Idrak.Abstraction.Devices.Cpu;

// float32's own products: c = op(a) · op(b) + β · c, written once over the float lanes. Each output starts at β · c (0
// where β is 0), or at the bias of a product with one, and takes a fused multiply-add of each term in k's order, so the
// tiles, the threads and the width change its speed alone: tiles of six rows by two vectors of columns over B packed a
// block of k at a time, the width measured per shape (every width that runs here timed alike). Every CPU path of a
// product and its bias starts from the bias (MatMulBias, MatMulMany, the experts' grouped products): a layer's bits do
// not depend on its path.
internal sealed unsafe partial class CpuBackend
{
    // Rows a tile takes, and values of k a packed block of B holds.
    private const int TileRows = 6, BlockK = 256;

    public override void BatchedMatMulKernel(Storage a, Storage b, Storage c, int batch, int m, int n, int k, bool transA, bool transB, float beta)
    {
        if (batch <= 0 || m <= 0 || n <= 0)
        {
            return;
        }

        if (Wide64(a, b, c))
        {
            Product64(a, b, c, batch, m, n, k, transA, transB, beta);
            return;
        }

        // A B kept as stored in a type read a value at a time (a recurrent layer's weights, a convolution's filters): each
        // value made float32 in registers where the step multiplies by it, each output's sum in this product's order from 0
        // (CpuBackend.StoredFilters.cs: the same bits), never packed wider.
        if (!NativeFloats(b) && NativeFloats(a) && NativeFloats(c) && !transA && beta == 0f && ElementReadable(b))
        {
            HostFilterProducts(a, b, c, batch, m, n, k, transB);
            return;
        }

        fixed (float* wa = D(a), wb = D(b), pc = V(c))
        {
            // A typed B is read through its type as it is packed (BType); a typed A a block of its rows at a time.
            var bType = NativeFloats(b) ? null : TypedB(b, "MatMul");
            if (NativeFloats(a))
            {
                Product(wa, wb, null, pc, batch, m, n, k, transA, transB, beta, bType: bType);
                return;
            }

            if (transA)
            {
                throw new NotSupportedException($"The CPU's MatMul reads a transposed A of {a.Type.Name} as float32's own only: read it through its type a block of rows at a time untransposed.");
            }

            int step = Math.Max(TileRows, ChunkValues / Math.Max(1, k) / TileRows * TileRows);
            using var ta = new TypedInput(a, wa, 0, (long)Math.Min(step, m) * k, "MatMul");
            for (int matrix = 0; matrix < batch; matrix++)
            {
                for (int i = 0; i < m; i += step)
                {
                    int rows = Math.Min(step, m - i);
                    long at = ((long)matrix * m + i) * k;
                    float* rowsA = ta.Range(at, (long)rows * k) + at;
                    float* bAt = bType is null ? wb + (long)matrix * k * n : wb;
                    Product(rowsA, bAt, null, pc + ((long)matrix * m + i) * n, 1, rows, n, k, false, transB, beta, bType: bType, bBase: bType is null ? 0 : (long)matrix * k * n);
                }
            }
        }
    }

    // A typed B's type, refused where its values need float64 (never narrowed).
    private static IElementType TypedB(Storage b, string operation) => WideValues(b.Type)
        ? throw new NotSupportedException($"The CPU's {operation} reads float32 values; {b.Type.Name}'s values need float64 (native kind {b.Type.Native}), which it never narrows: its float64 lane is not built.")
        : b.Type;

    // Each product with a bias through MatMulBias (each output's sum started from its bias), the others through MatMul: the
    // bits of each layer's own product, whichever path it takes.
    public override void MatMulManyKernel(Storage a, int m, int k, ReadOnlySpan<(Storage Weight, Storage? Bias, Storage Output, int Columns)> products)
    {
        foreach (var (weight, bias, output, columns) in products)
        {
            if (bias is null || !MatMulBiasKernel(a, weight, bias, output, m, columns, k))
            {
                MatMul(a, weight, output, m, columns, k, false, false, 0f);
                if (bias is not null)
                {
                    AddRowVector(output, bias, output, m, columns);
                }
            }
        }
    }

    public override bool MatMulBiasKernel(Storage a, Storage b, Storage bias, Storage c, int m, int n, int k)
    {
        if (m <= 0 || n <= 0)
        {
            return true;
        }

        fixed (float* wa = D(a), wb = D(b), wbias = D(bias), pc = V(c))
        {
            using var tbias = new TypedInput(bias, wbias, 0, n, "MatMulBias");
            float* pbias = tbias.Range(0, n);
            var bType = NativeFloats(b) ? null : TypedB(b, "MatMulBias");
            // A typed A read through its type a block of rows at a time (each output row its own sum, from the bias).
            int step = NativeFloats(a) ? m : Math.Max(TileRows, ChunkValues / Math.Max(1, k) / TileRows * TileRows);
            using var ta = new TypedInput(a, wa, 1, (long)Math.Min(step, m) * k, "MatMulBias");
            for (int i = 0; i < m; i += step)
            {
                int rows = Math.Min(step, m - i);
                Product(ta.Range((long)i * k, (long)rows * k) + (long)i * k, wb, pbias, pc + (long)i * n, 1, rows, n, k, false, false, 0f, bType: bType);
            }
        }

        return true;
    }

    // `lda`: the step between A's rows where it is not transposed (0: k, its rows packed). `bType`: B's type where its words
    // hold another type's values (read through it as B is packed, from element `bBase` on), else null.
    // A view's planes (aStride, bStride: the step between matrices, 0 for one shared, negative where packed; lda, ldb:
    // between stored rows, 0 or less where packed) are read where they lie.
    private static void Product(float* a, float* b, float* bias, float* c, int batch, int m, int n, int k, bool transA, bool transB, float beta, long lda = 0,
        IElementType? bType = null, long bBase = 0, long aStride = -1, long bStride = -1, long ldb = 0, bool tiles = false)
    {
        var shape = new ProductShape(a, b, bias, c, batch, m, n, k, transA, transB, beta, lda > 0 ? lda : transA ? m : k, bType, bBase,
            aStride >= 0 ? aStride : (long)m * k, bStride >= 0 ? bStride : (long)k * n, ldb > 0 ? ldb : transB ? k : n);
        var run = new ProductRun(shape, tiles);
        run.Run(ChosenLanes(bType is null ? CpuLaneSites.MatMul : CpuLaneSites.MatMulTypedB, SizeClass((long)batch * m), SizeClass(n) << 6 | SizeClass(k), ref run));
    }

    private readonly struct ProductShape(float* a, float* b, float* bias, float* c, int batch, int m, int n, int k, bool transA, bool transB, float beta, long lda,
        IElementType? bType, long bBase, long aStride, long bStride, long ldb)
    {
        public readonly float* A = a, B = b, Bias = bias, C = c;
        public readonly int Batch = batch, M = m, N = n, K = k;
        public readonly bool TransA = transA, TransB = transB;
        public readonly float Beta = beta;
        public readonly long Lda = lda, BBase = bBase, AStride = aStride, BStride = bStride, Ldb = ldb;
        public readonly IElementType? BType = bType;

        public ProductShape WithC(float* to) => new(A, B, Bias, to, Batch, M, N, K, TransA, TransB, 0f, Lda, BType, BBase, AStride, BStride, Ldb);
    }

    // `tiles`: the tiles at any rows (float32 rows' product lane, ProductLaneId: the few-row kernel is no candidate there).
    private struct ProductRun(ProductShape shape, bool tiles = false) : ILanesRun
    {
        private ProductShape _shape = shape;
        private readonly bool _tiles = tiles;

        public readonly void Run(Lanes lanes)
        {
            // A few rows of x by a B transposed (MatMul's transposeB, a float32 table's rows) by the rows' own kernel where this
            // CPU has one: every width's bits, so whichever width was measured.
            if (!_tiles && lanes != Lanes.One && FewRowsOverRows(_shape))
            {
                return;
            }

            switch (lanes)
            {
                case Lanes.Wide512:
                    Products<Vector512<float>, F512>(_shape);
                    break;
                case Lanes.Wide256:
                    Products<Vector256<float>, F256>(_shape);
                    break;
                case Lanes.Wide128:
                    Products<Vector128<float>, F128>(_shape);
                    break;
                default:
                    Products<float, F1>(_shape);
                    break;
            }
        }

        public void Redirect(ref Scratch scratch) => _shape = _shape.WithC(scratch.Take((long)_shape.Batch * _shape.M * _shape.N));
    }

    // The product's tiles over the threads: each item a matrix of the batch, a panel of two vectors of columns and a group
    // of rows, its B packed a block of k at a time; a few rows by a B as it is stored ([k, n], float32) by StreamProducts.
    private static void Products<TV, TF>(in ProductShape s) where TV : unmanaged where TF : struct, IFloats<TV>
    {
        if (s.M <= CpuTuning.FewRows && !s.TransB && s.BType is null)
        {
            StreamProducts<TV, TF>(s);
            return;
        }

        int panel = 2 * TF.Count;
        int panels = (s.N + panel - 1) / panel;
        long work = (long)s.Batch * s.M * s.N * Math.Max(1, s.K);
        int threads = ComputeResources.MaxCpuThreads;
        int rowGroups = 1;
        if (threads > 1 && work >= ParallelThreshold)
        {
            // Enough items for every thread (a few each), rows grouped by whole tiles.
            long items = (long)s.Batch * panels;
            int wanted = (int)Math.Clamp((threads * 4 + items - 1) / Math.Max(1, items), 1, (s.M + TileRows - 1) / TileRows);
            rowGroups = wanted;
        }

        int rowsPerGroup = ((s.M + rowGroups - 1) / rowGroups + TileRows - 1) / TileRows * TileRows;
        rowGroups = (s.M + rowsPerGroup - 1) / rowsPerGroup;
        var body = new ProductBody<TV, TF> { Shape = s, Panels = panels, RowGroups = rowGroups, RowsPerGroup = rowsPerGroup };
        int count = s.Batch * panels * rowGroups;
        if (threads <= 1 || work < ParallelThreshold || count == 1)
        {
            body.Run(0, count);
            return;
        }

        CpuRanges.Run(count, 1, count, threads, ref body);
    }

    private struct ProductBody<TV, TF> : IRangeBody where TV : unmanaged where TF : struct, IFloats<TV>
    {
        public ProductShape Shape;
        public int Panels, RowGroups, RowsPerGroup;

        // (Its items need no worker's buffers.)
        void IRangeBody.Run(int first, int last, CpuWorker worker) => Run(first, last);

        public readonly void Run(int first, int last)
        {
            int panel = 2 * TF.Count;
            float* packed = stackalloc float[BlockK * 2 * 16];
            float* tile = stackalloc float[TileRows * 2 * 16];
            var s = Shape;

            // A typed B's values read this thread's own way: a run of a row (or a column's k values) through the type, from
            // the unit holding its first.
            float* temp = null;
            if (s.BType is { } bt)
            {
                int unit = Math.Max(1, bt.Description.UnitValues);
                float* room = stackalloc float[2 * (unit + BlockK + 32)];
                temp = room;
            }

            for (int item = first; item < last; item++)
            {
                int group = item % RowGroups, rest = item / RowGroups, p = rest % Panels, matrix = rest / Panels;
                int j0 = p * panel, columns = Math.Min(panel, s.N - j0);
                int i0 = group * RowsPerGroup, i1 = Math.Min(s.M, i0 + RowsPerGroup);
                float* a = s.A + matrix * s.AStride, b = s.B + matrix * s.BStride, c = s.C + (long)matrix * s.M * s.N;
                Start(s, c, i0, i1, j0, columns);
                for (int k0 = 0; k0 < s.K; k0 += BlockK)
                {
                    int kc = Math.Min(BlockK, s.K - k0);
                    if (s.BType is { } type)
                    {
                        PackTyped(type, s.B, s.BBase + matrix * s.BStride, s.Ldb, s.TransB, k0, kc, j0, columns, panel, packed, temp);
                    }
                    else
                    {
                        Pack(b, s.Ldb, s.TransB, k0, kc, j0, columns, panel, packed);
                    }
                    for (int i = i0; i < i1; i += TileRows)
                    {
                        int rows = Math.Min(TileRows, i1 - i);
                        bool whole = rows == TileRows && columns == panel;
                        float* target = whole ? c + (long)i * s.N + j0 : tile;
                        nint ldc = whole ? s.N : panel;
                        if (!whole)
                        {
                            new Span<float>(tile, TileRows * panel).Clear();
                            for (int r = 0; r < rows; r++)
                            {
                                new ReadOnlySpan<float>(c + (long)(i + r) * s.N + j0, columns).CopyTo(new Span<float>(tile + r * panel, panel));
                            }
                        }

                        // A's six rows at k0 (rows past the tile's read its first, their sums dropped) and the step between k's.
                        nint step = s.TransA ? (nint)s.Lda : 1;
                        float* r0 = Row(a, s, i, k0), r1 = Row(a, s, rows > 1 ? i + 1 : i, k0), r2 = Row(a, s, rows > 2 ? i + 2 : i, k0);
                        float* r3 = Row(a, s, rows > 3 ? i + 3 : i, k0), r4 = Row(a, s, rows > 4 ? i + 4 : i, k0), r5 = Row(a, s, rows > 5 ? i + 5 : i, k0);
                        Tile<TV, TF>(r0, r1, r2, r3, r4, r5, step, packed, kc, target, ldc);
                        if (!whole)
                        {
                            for (int r = 0; r < rows; r++)
                            {
                                new ReadOnlySpan<float>(tile + r * panel, columns).CopyTo(new Span<float>(c + (long)(i + r) * s.N + j0, columns));
                            }
                        }
                    }
                }
            }
        }

        // Row i of op(a) at k0.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static float* Row(float* a, in ProductShape s, int i, int k0) => s.TransA ? a + k0 * s.Lda + i : a + i * s.Lda + k0;
    }

    // A few rows of op(a) by a B stored [k, n] of float32, read where it lies (a GGUF float32 weight as it loads): each item
    // a matrix and a run of whole cache lines of columns, its outputs started (Start) and then B's rows read once each, in
    // k's order, four at a time, every row of a fused into its outputs (each term fused in k's order, as Tile's: the same
    // bits, without B packed a block at a time for each panel of 16 columns and six rows of tile computed for one). A run's
    // outputs stay in L1 across k: as many columns as a quarter of it holds for every row, fewer to give every thread one
    // (each B row's run then the longest the threads allow: measured on a float32 model's decoding, a run a thread ran
    // fastest, and every split of a thread's run into more slower).
    private static void StreamProducts<TV, TF>(in ProductShape s) where TV : unmanaged where TF : struct, IFloats<TV>
    {
        int threads = ComputeResources.MaxCpuThreads;
        long work = (long)s.Batch * s.M * s.N * Math.Max(1, s.K);
        int most = Math.Max(16, CpuTuning.Machine.L1 / 4 / (sizeof(float) * s.M) / 16 * 16);
        int width = (int)Math.Clamp(((s.N + threads - 1) / threads + 15) / 16 * 16, 16, most);
        int runs = (s.N + width - 1) / width;
        var body = new StreamBody<TV, TF> { Shape = s, Width = width, Runs = runs };
        int count = s.Batch * runs;
        if (threads <= 1 || work < ParallelThreshold || count == 1)
        {
            body.Run(0, count);
            return;
        }

        CpuRanges.Run(count, 1, count, threads, ref body);
    }

    private struct StreamBody<TV, TF> : IRangeBody where TV : unmanaged where TF : struct, IFloats<TV>
    {
        public ProductShape Shape;
        public int Width, Runs;

        // (Its items need no worker's buffers.)
        void IRangeBody.Run(int first, int last, CpuWorker worker) => Run(first, last);

        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        public readonly void Run(int first, int last)
        {
            var s = Shape;
            int w = TF.Count;
            for (int item = first; item < last; item++)
            {
                int matrix = item / Runs, j0 = item % Runs * Width, columns = Math.Min(Width, s.N - j0), whole = columns / w * w;
                float* a = s.A + matrix * s.AStride, b = s.B + matrix * s.BStride + j0, c = s.C + (long)matrix * s.M * s.N + j0;
                Start(s, c - j0, 0, s.M, j0, columns);
                int p = 0;
                for (; p + 4 <= s.K; p += 4)
                {
                    float* b0 = b + p * s.Ldb, b1 = b0 + s.Ldb, b2 = b1 + s.Ldb, b3 = b2 + s.Ldb;
                    for (int i = 0; i < s.M; i++)
                    {
                        float x0 = A(a, s, i, p), x1 = A(a, s, i, p + 1), x2 = A(a, s, i, p + 2), x3 = A(a, s, i, p + 3);
                        TV v0 = TF.All(x0), v1 = TF.All(x1), v2 = TF.All(x2), v3 = TF.All(x3);
                        float* ci = c + (long)i * s.N;
                        int j = 0;
                        for (; j < whole; j += w)
                        {
                            var y = TF.Fma(v0, TF.Load(b0 + j), TF.Load(ci + j));
                            y = TF.Fma(v1, TF.Load(b1 + j), y);
                            y = TF.Fma(v2, TF.Load(b2 + j), y);
                            TF.Store(ci + j, TF.Fma(v3, TF.Load(b3 + j), y));
                        }

                        for (; j < columns; j++)
                        {
                            float y = F1.Fma(x0, b0[j], ci[j]);
                            y = F1.Fma(x1, b1[j], y);
                            y = F1.Fma(x2, b2[j], y);
                            ci[j] = F1.Fma(x3, b3[j], y);
                        }
                    }
                }

                for (; p < s.K; p++)
                {
                    float* bp = b + p * s.Ldb;
                    for (int i = 0; i < s.M; i++)
                    {
                        float x = A(a, s, i, p);
                        TV v = TF.All(x);
                        float* ci = c + (long)i * s.N;
                        int j = 0;
                        for (; j < whole; j += w)
                        {
                            TF.Store(ci + j, TF.Fma(v, TF.Load(bp + j), TF.Load(ci + j)));
                        }

                        for (; j < columns; j++)
                        {
                            ci[j] = F1.Fma(x, bp[j], ci[j]);
                        }
                    }
                }
            }
        }

        // op(a)'s value at row i, k p.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static float A(float* a, in ProductShape s, int i, int p) => s.TransA ? a[(long)p * s.Lda + i] : a[(long)i * s.Lda + p];
    }

    // A few rows of op(a) (at most FewRows, not transposed) by a B stored transposed, [n, k] rows of float32 (MatMul with
    // transposeB: a float32 table's rows, as a tied output projection reads its token table at a decoding step; float32
    // rows kept as stored take the tiles, ProductOverRows, as their product lane): each item a matrix and a group of
    // B's rows (a group of outputs), its outputs started (Start) and then made a few values of k at a time in k's order,
    // every row of a fused into its outputs (each term fused in k's order, as Tile's and StreamProducts': the same bits).
    // B's rows are transposed in registers as they are read, not packed a block at a time into memory for six rows of tile
    // (the packing's shuffles and stores, and a tile's rows past a few, were a decoding step's cost): AVX2's kernel loads
    // each 128-bit half of 8 rows' values into its place (half the 8x8 transpose in the loads) and transposes 4x4 within
    // each half; NEON's transposes 4 values of 4 rows. False where this CPU has neither, the vector paths (IDRAK_CPU_VECTORS:
    // portable, scalar) leave out the platform's own instructions, or IDRAK_CPU_HIDE takes it away (rows.stream): the tiles then.
    private static bool FewRowsOverRows(in ProductShape s)
    {
        if (!RowsKernelRuns(s.K) || !s.TransB || s.TransA || s.BType is not null || s.M < 1 || s.M > CpuTuning.FewRows || s.N < 1)
        {
            return false;
        }

        if (Avx2.IsSupported && Fma.IsSupported)
        {
            RowsProducts<Avx2Rows>(s);
            return true;
        }

        if (System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.IsSupported)
        {
            RowsProducts<NeonRows>(s);
            return true;
        }

        return false;
    }

    // Whether the few-row kernel runs here for rows of `k` values: this CPU has AVX2 and FMA, or NEON, the vector paths take
    // the platform's own instructions, and IDRAK_CPU_HIDE does not take it away (rows.stream).
    private static bool RowsKernelRuns(int k) => !CpuRetimes.RowsStreamHidden && k >= 4
        && ComputeResources.CpuVectors is not (CpuVectorPaths.Portable or CpuVectorPaths.Scalar)
        && (Avx2.IsSupported && Fma.IsSupported || System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.IsSupported);

    // The items (a matrix and a run of outputs) over the threads, as StreamProducts spreads its runs.
    private static void RowsProducts<TK>(in ProductShape s) where TK : struct, IRowsKernel
    {
        int width = TK.Group * RowsGroups, runs = (s.N + width - 1) / width, count = s.Batch * runs;
        long work = (long)s.Batch * s.M * s.N * s.K;
        int threads = ComputeResources.MaxCpuThreads;
        var body = new RowsBody<TK> { Shape = s, Width = width, Runs = runs };
        if (threads <= 1 || work < ParallelThreshold || count == 1)
        {
            body.Run(0, count);
            return;
        }

        CpuRanges.Run(count, 1, count, threads, ref body);
    }

    // Groups of outputs (B's rows) a pass takes: each output's terms are one chain of fused multiply-adds in k's order, so a
    // second group's chains (and the other rows of x) keep the multiply-adds in flight while a group's transposes run; more
    // groups read more of B's rows at once, which the memory's prefetching follows worse (measured on a decoding step's
    // products: two groups the fastest for one row of x and for four). Any grouping gives the same bits.
    private const int RowsGroups = 2;

    // A kernel of FewRowsOverRows: `Group` outputs (B's rows) a vector of sums; Pass makes `TG` groups for `TR` rows of x.
    private interface IRowsKernel
    {
        static abstract int Group { get; }

        static abstract void Pass<TR, TG>(float* x, long lda, float* w, long ldb, int k, float* c, long ldc) where TR : struct, IRowCount where TG : struct, IRowCount;
    }

    private struct RowsBody<TK> : IRangeBody where TK : struct, IRowsKernel
    {
        public ProductShape Shape;
        public int Width, Runs;

        // (Its items need no worker's buffers.)
        void IRangeBody.Run(int first, int last, CpuWorker worker) => Run(first, last);

        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        public readonly void Run(int first, int last)
        {
            var s = Shape;
            int g = TK.Group;
            for (int item = first; item < last; item++)
            {
                int matrix = item / Runs, j0 = item % Runs * Width, columns = Math.Min(Width, s.N - j0);
                float* a = s.A + matrix * s.AStride, b = s.B + matrix * s.BStride + j0 * s.Ldb, c = s.C + (long)matrix * s.M * s.N;
                Start(s, c, 0, s.M, j0, columns);
                c += j0;
                int whole = columns / g;
                for (int i = 0; i < s.M; i += 4)
                {
                    int rows = Math.Min(4, s.M - i);
                    float* xi = a + i * s.Lda, ci = c + i * s.N;
                    // The run's whole groups by passes of RowsGroups groups (the last of an odd count alone), the rest one at a time.
                    for (int done = 0; done < whole;)
                    {
                        int take = Math.Min(RowsGroups, whole - done);
                        RowsPass<TK>(rows, take, xi, s.Lda, b + done * g * s.Ldb, s.Ldb, s.K, ci + done * g, s.N);
                        done += take;
                    }

                    if (columns > whole * g)
                    {
                        RowsOneByOne(xi, s.Lda, rows, b + whole * g * s.Ldb, s.Ldb, s.K, ci + whole * g, s.N, columns - whole * g, 0);
                    }
                }
            }
        }
    }

    // A pass of `take` groups (1 or 2) for `rows` rows of x (1 to 4): the kernel's pass for those constants.
    private static void RowsPass<TK>(int rows, int take, float* x, long lda, float* w, long ldb, int k, float* c, long ldc) where TK : struct, IRowsKernel
    {
        switch (rows * 4 + take)
        {
            case 4 + 2: TK.Pass<OneRow, TwoRows>(x, lda, w, ldb, k, c, ldc); break;
            case 4 + 1: TK.Pass<OneRow, OneRow>(x, lda, w, ldb, k, c, ldc); break;
            case 8 + 2: TK.Pass<TwoRows, TwoRows>(x, lda, w, ldb, k, c, ldc); break;
            case 8 + 1: TK.Pass<TwoRows, OneRow>(x, lda, w, ldb, k, c, ldc); break;
            case 12 + 2: TK.Pass<ThreeRows, TwoRows>(x, lda, w, ldb, k, c, ldc); break;
            case 12 + 1: TK.Pass<ThreeRows, OneRow>(x, lda, w, ldb, k, c, ldc); break;
            case 16 + 2: TK.Pass<FourRows, TwoRows>(x, lda, w, ldb, k, c, ldc); break;
            default: TK.Pass<FourRows, OneRow>(x, lda, w, ldb, k, c, ldc); break;
        }
    }

    // Outputs [0, columns) of `m` rows from k's value `from` on, one value at a time (each term fused in k's order): a
    // run's outputs past its last whole group, and the values of k past a pass's last step.
    private static void RowsOneByOne(float* x, long lda, int m, float* w, long ldb, int k, float* c, long ldc, int columns, int from)
    {
        for (int i = 0; i < m; i++)
        {
            float* xi = x + i * lda;
            for (int j = 0; j < columns; j++)
            {
                float* wj = w + j * ldb;
                float sum = c[i * ldc + j];
                for (int p = from; p < k; p++)
                {
                    sum = MathF.FusedMultiplyAdd(xi[p], wj[p], sum);
                }

                c[i * ldc + j] = sum;
            }
        }
    }

    // A count a pass takes (rows of x, groups of outputs), a constant to the JIT: its sums in registers.
    private interface IRowCount
    {
        static abstract int Count { get; }
    }

    private struct OneRow : IRowCount
    {
        public static int Count => 1;
    }

    private struct TwoRows : IRowCount
    {
        public static int Count => 2;
    }

    private struct ThreeRows : IRowCount
    {
        public static int Count => 3;
    }

    private struct FourRows : IRowCount
    {
        public static int Count => 4;
    }

    // AVX2 and FMA: 8 outputs (8 rows of B) a vector of sums. A step of 4 values of k: B's 8 rows at p, each 128-bit half
    // loaded into its place (rows 0-3 low, rows 4-7 high: half the 8x8 transpose in the loads), then transposed 4x4 within
    // each half (v_t: the 8 outputs' values at p + t); each row of x's terms fused in k's order into its sums.
    private struct Avx2Rows : IRowsKernel
    {
        public static int Group => 8;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void Step<TR>(float* r, long ldb, float* x0, float* x1, float* x2, float* x3,
            ref Vector256<float> c0, ref Vector256<float> c1, ref Vector256<float> c2, ref Vector256<float> c3) where TR : struct, IRowCount
        {
            var q0 = Avx.InsertVector128(Sse.LoadVector128(r).ToVector256Unsafe(), Sse.LoadVector128(r + 4 * ldb), 1);
            var q1 = Avx.InsertVector128(Sse.LoadVector128(r + ldb).ToVector256Unsafe(), Sse.LoadVector128(r + 5 * ldb), 1);
            var q2 = Avx.InsertVector128(Sse.LoadVector128(r + 2 * ldb).ToVector256Unsafe(), Sse.LoadVector128(r + 6 * ldb), 1);
            var q3 = Avx.InsertVector128(Sse.LoadVector128(r + 3 * ldb).ToVector256Unsafe(), Sse.LoadVector128(r + 7 * ldb), 1);
            var t0 = Avx.UnpackLow(q0, q1);
            var t1 = Avx.UnpackHigh(q0, q1);
            var t2 = Avx.UnpackLow(q2, q3);
            var t3 = Avx.UnpackHigh(q2, q3);
            var v0 = Avx.Shuffle(t0, t2, 0x44);
            var v1 = Avx.Shuffle(t0, t2, 0xEE);
            var v2 = Avx.Shuffle(t1, t3, 0x44);
            var v3 = Avx.Shuffle(t1, t3, 0xEE);
            c0 = Terms(x0, v0, v1, v2, v3, c0);
            if (TR.Count > 1)
            {
                c1 = Terms(x1, v0, v1, v2, v3, c1);
            }

            if (TR.Count > 2)
            {
                c2 = Terms(x2, v0, v1, v2, v3, c2);
            }

            if (TR.Count > 3)
            {
                c3 = Terms(x3, v0, v1, v2, v3, c3);
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<float> Terms(float* x, Vector256<float> v0, Vector256<float> v1, Vector256<float> v2, Vector256<float> v3, Vector256<float> c)
        {
            c = Fma.MultiplyAdd(Vector256.Create(x[0]), v0, c);
            c = Fma.MultiplyAdd(Vector256.Create(x[1]), v1, c);
            c = Fma.MultiplyAdd(Vector256.Create(x[2]), v2, c);
            return Fma.MultiplyAdd(Vector256.Create(x[3]), v3, c);
        }

        // Sum i of the pass (i < rows · groups): row i % rows of group i / rows, at c + that row · ldc + that group · 8.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static float* Sum(float* c, long ldc, int rows, int i) => c + i % rows * ldc + i / rows * 8;

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static void Pass<TR, TG>(float* x0, long lda, float* w, long ldb, int k, float* c, long ldc) where TR : struct, IRowCount where TG : struct, IRowCount
        {
            int rows = TR.Count, n = TR.Count * TG.Count;
            float* x1 = rows > 1 ? x0 + lda : x0, x2 = rows > 2 ? x0 + 2 * lda : x0, x3 = rows > 3 ? x0 + 3 * lda : x0;
            long group = 8 * ldb;
            var a0 = Avx.LoadVector256(c);
            var a1 = n > 1 ? Avx.LoadVector256(Sum(c, ldc, rows, 1)) : default;
            var a2 = n > 2 ? Avx.LoadVector256(Sum(c, ldc, rows, 2)) : default;
            var a3 = n > 3 ? Avx.LoadVector256(Sum(c, ldc, rows, 3)) : default;
            var a4 = n > 4 ? Avx.LoadVector256(Sum(c, ldc, rows, 4)) : default;
            var a5 = n > 5 ? Avx.LoadVector256(Sum(c, ldc, rows, 5)) : default;
            var a6 = n > 6 ? Avx.LoadVector256(Sum(c, ldc, rows, 6)) : default;
            var a7 = n > 7 ? Avx.LoadVector256(Sum(c, ldc, rows, 7)) : default;
            int p = 0;
            for (; p + 4 <= k; p += 4)
            {
                float* r = w + p;
                float* y0 = x0 + p, y1 = x1 + p, y2 = x2 + p, y3 = x3 + p;
                if (rows == 1)
                {
                    Step<TR>(r, ldb, y0, y1, y2, y3, ref a0, ref a0, ref a0, ref a0);
                    if (TG.Count > 1)
                    {
                        Step<TR>(r + group, ldb, y0, y1, y2, y3, ref a1, ref a1, ref a1, ref a1);
                    }

                }
                else if (rows == 2)
                {
                    Step<TR>(r, ldb, y0, y1, y2, y3, ref a0, ref a1, ref a1, ref a1);
                    if (TG.Count > 1)
                    {
                        Step<TR>(r + group, ldb, y0, y1, y2, y3, ref a2, ref a3, ref a3, ref a3);
                    }

                }
                else if (rows == 3)
                {
                    Step<TR>(r, ldb, y0, y1, y2, y3, ref a0, ref a1, ref a2, ref a2);
                    if (TG.Count > 1)
                    {
                        Step<TR>(r + group, ldb, y0, y1, y2, y3, ref a3, ref a4, ref a5, ref a5);
                    }
                }
                else
                {
                    Step<TR>(r, ldb, y0, y1, y2, y3, ref a0, ref a1, ref a2, ref a3);
                    if (TG.Count > 1)
                    {
                        Step<TR>(r + group, ldb, y0, y1, y2, y3, ref a4, ref a5, ref a6, ref a7);
                    }
                }
            }

            Avx.Store(c, a0);
            if (n > 1)
            {
                Avx.Store(Sum(c, ldc, rows, 1), a1);
            }

            if (n > 2)
            {
                Avx.Store(Sum(c, ldc, rows, 2), a2);
            }

            if (n > 3)
            {
                Avx.Store(Sum(c, ldc, rows, 3), a3);
            }

            if (n > 4)
            {
                Avx.Store(Sum(c, ldc, rows, 4), a4);
            }

            if (n > 5)
            {
                Avx.Store(Sum(c, ldc, rows, 5), a5);
            }

            if (n > 6)
            {
                Avx.Store(Sum(c, ldc, rows, 6), a6);
            }

            if (n > 7)
            {
                Avx.Store(Sum(c, ldc, rows, 7), a7);
            }

            if (p < k)
            {
                RowsOneByOne(x0, lda, rows, w, ldb, k, c, ldc, 8 * TG.Count, p);
            }
        }
    }

    // NEON: 4 outputs (4 rows of B) a vector of sums. A step of 4 values of k: B's 4 rows at p transposed 4x4 (TRN1 and
    // TRN2, then ZIP1 and ZIP2 of their 64-bit halves: v_t, the 4 outputs' values at p + t); each row of x's terms fused in
    // k's order into its sums (FMLA).
    private struct NeonRows : IRowsKernel
    {
        public static int Group => 4;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void Step<TR>(float* r, long ldb, float* x0, float* x1, float* x2, float* x3,
            ref Vector128<float> c0, ref Vector128<float> c1, ref Vector128<float> c2, ref Vector128<float> c3) where TR : struct, IRowCount
        {
            var r0 = System.Runtime.Intrinsics.Arm.AdvSimd.LoadVector128(r);
            var r1 = System.Runtime.Intrinsics.Arm.AdvSimd.LoadVector128(r + ldb);
            var r2 = System.Runtime.Intrinsics.Arm.AdvSimd.LoadVector128(r + 2 * ldb);
            var r3 = System.Runtime.Intrinsics.Arm.AdvSimd.LoadVector128(r + 3 * ldb);
            var t0 = System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.TransposeEven(r0, r1).AsUInt64();
            var t1 = System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.TransposeOdd(r0, r1).AsUInt64();
            var t2 = System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.TransposeEven(r2, r3).AsUInt64();
            var t3 = System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.TransposeOdd(r2, r3).AsUInt64();
            var v0 = System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.ZipLow(t0, t2).AsSingle();
            var v1 = System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.ZipLow(t1, t3).AsSingle();
            var v2 = System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.ZipHigh(t0, t2).AsSingle();
            var v3 = System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.ZipHigh(t1, t3).AsSingle();
            c0 = Terms(x0, v0, v1, v2, v3, c0);
            if (TR.Count > 1)
            {
                c1 = Terms(x1, v0, v1, v2, v3, c1);
            }

            if (TR.Count > 2)
            {
                c2 = Terms(x2, v0, v1, v2, v3, c2);
            }

            if (TR.Count > 3)
            {
                c3 = Terms(x3, v0, v1, v2, v3, c3);
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector128<float> Terms(float* x, Vector128<float> v0, Vector128<float> v1, Vector128<float> v2, Vector128<float> v3, Vector128<float> c)
        {
            c = System.Runtime.Intrinsics.Arm.AdvSimd.FusedMultiplyAdd(c, v0, Vector128.Create(x[0]));
            c = System.Runtime.Intrinsics.Arm.AdvSimd.FusedMultiplyAdd(c, v1, Vector128.Create(x[1]));
            c = System.Runtime.Intrinsics.Arm.AdvSimd.FusedMultiplyAdd(c, v2, Vector128.Create(x[2]));
            return System.Runtime.Intrinsics.Arm.AdvSimd.FusedMultiplyAdd(c, v3, Vector128.Create(x[3]));
        }

        // Sum i of the pass (i < rows · groups): row i % rows of group i / rows, at c + that row · ldc + that group · 4.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static float* Sum(float* c, long ldc, int rows, int i) => c + i % rows * ldc + i / rows * 4;

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static void Pass<TR, TG>(float* x0, long lda, float* w, long ldb, int k, float* c, long ldc) where TR : struct, IRowCount where TG : struct, IRowCount
        {
            int rows = TR.Count, n = TR.Count * TG.Count;
            float* x1 = rows > 1 ? x0 + lda : x0, x2 = rows > 2 ? x0 + 2 * lda : x0, x3 = rows > 3 ? x0 + 3 * lda : x0;
            long group = 4 * ldb;
            var a0 = System.Runtime.Intrinsics.Arm.AdvSimd.LoadVector128(c);
            var a1 = n > 1 ? System.Runtime.Intrinsics.Arm.AdvSimd.LoadVector128(Sum(c, ldc, rows, 1)) : default;
            var a2 = n > 2 ? System.Runtime.Intrinsics.Arm.AdvSimd.LoadVector128(Sum(c, ldc, rows, 2)) : default;
            var a3 = n > 3 ? System.Runtime.Intrinsics.Arm.AdvSimd.LoadVector128(Sum(c, ldc, rows, 3)) : default;
            var a4 = n > 4 ? System.Runtime.Intrinsics.Arm.AdvSimd.LoadVector128(Sum(c, ldc, rows, 4)) : default;
            var a5 = n > 5 ? System.Runtime.Intrinsics.Arm.AdvSimd.LoadVector128(Sum(c, ldc, rows, 5)) : default;
            var a6 = n > 6 ? System.Runtime.Intrinsics.Arm.AdvSimd.LoadVector128(Sum(c, ldc, rows, 6)) : default;
            var a7 = n > 7 ? System.Runtime.Intrinsics.Arm.AdvSimd.LoadVector128(Sum(c, ldc, rows, 7)) : default;
            int p = 0;
            for (; p + 4 <= k; p += 4)
            {
                float* r = w + p;
                float* y0 = x0 + p, y1 = x1 + p, y2 = x2 + p, y3 = x3 + p;
                if (rows == 1)
                {
                    Step<TR>(r, ldb, y0, y1, y2, y3, ref a0, ref a0, ref a0, ref a0);
                    if (TG.Count > 1)
                    {
                        Step<TR>(r + group, ldb, y0, y1, y2, y3, ref a1, ref a1, ref a1, ref a1);
                    }

                }
                else if (rows == 2)
                {
                    Step<TR>(r, ldb, y0, y1, y2, y3, ref a0, ref a1, ref a1, ref a1);
                    if (TG.Count > 1)
                    {
                        Step<TR>(r + group, ldb, y0, y1, y2, y3, ref a2, ref a3, ref a3, ref a3);
                    }

                }
                else if (rows == 3)
                {
                    Step<TR>(r, ldb, y0, y1, y2, y3, ref a0, ref a1, ref a2, ref a2);
                    if (TG.Count > 1)
                    {
                        Step<TR>(r + group, ldb, y0, y1, y2, y3, ref a3, ref a4, ref a5, ref a5);
                    }
                }
                else
                {
                    Step<TR>(r, ldb, y0, y1, y2, y3, ref a0, ref a1, ref a2, ref a3);
                    if (TG.Count > 1)
                    {
                        Step<TR>(r + group, ldb, y0, y1, y2, y3, ref a4, ref a5, ref a6, ref a7);
                    }
                }
            }

            System.Runtime.Intrinsics.Arm.AdvSimd.Store(c, a0);
            if (n > 1)
            {
                System.Runtime.Intrinsics.Arm.AdvSimd.Store(Sum(c, ldc, rows, 1), a1);
            }

            if (n > 2)
            {
                System.Runtime.Intrinsics.Arm.AdvSimd.Store(Sum(c, ldc, rows, 2), a2);
            }

            if (n > 3)
            {
                System.Runtime.Intrinsics.Arm.AdvSimd.Store(Sum(c, ldc, rows, 3), a3);
            }

            if (n > 4)
            {
                System.Runtime.Intrinsics.Arm.AdvSimd.Store(Sum(c, ldc, rows, 4), a4);
            }

            if (n > 5)
            {
                System.Runtime.Intrinsics.Arm.AdvSimd.Store(Sum(c, ldc, rows, 5), a5);
            }

            if (n > 6)
            {
                System.Runtime.Intrinsics.Arm.AdvSimd.Store(Sum(c, ldc, rows, 6), a6);
            }

            if (n > 7)
            {
                System.Runtime.Intrinsics.Arm.AdvSimd.Store(Sum(c, ldc, rows, 7), a7);
            }

            if (p < k)
            {
                RowsOneByOne(x0, lda, rows, w, ldb, k, c, ldc, 4 * TG.Count, p);
            }
        }
    }

    // Each output's start: β · c (0 where β is 0), or the bias.
    private static void Start(in ProductShape s, float* c, int i0, int i1, int j0, int columns)
    {
        for (int i = i0; i < i1; i++)
        {
            var row = new Span<float>(c + (long)i * s.N + j0, columns);
            if (s.Bias != null)
            {
                new ReadOnlySpan<float>(s.Bias + j0, columns).CopyTo(row);
            }
            else if (s.Beta == 0f)
            {
                row.Clear();
            }
            else if (s.Beta != 1f)
            {
                for (int j = 0; j < columns; j++)
                {
                    row[j] *= s.Beta;
                }
            }
        }
    }

    // B's values [k0, k0 + kc) × [j0, j0 + columns) packed k by k, `panel` a k (zeros past the columns); `ldb` the step
    // between B's stored rows (k's rows, or n's where transposed).
    private static void Pack(float* b, long ldb, bool transB, int k0, int kc, int j0, int columns, int panel, float* packed)
    {
        if (transB && Avx.IsSupported && panel == 16 && columns == 16)
        {
            PackRows16(b + j0 * ldb + k0, ldb, kc, packed);
            return;
        }

        for (int kk = 0; kk < kc; kk++)
        {
            float* to = packed + kk * panel;
            if (transB)
            {
                for (int j = 0; j < columns; j++)
                {
                    to[j] = b[(j0 + j) * ldb + k0 + kk];
                }
            }
            else
            {
                new ReadOnlySpan<float>(b + (k0 + kk) * ldb + j0, columns).CopyTo(new Span<float>(to, columns));
            }

            for (int j = columns; j < panel; j++)
            {
                to[j] = 0f;
            }
        }
    }

    // Pack of 16 stored rows of B (transposed: `ldb` floats apart, kc values of k each from `rows`): 8 values of 8 rows at a
    // time transposed in registers (AVX's unpacks and lane permutes, an 8x8 transpose), each k's 16 values side by side as
    // Pack places them; the values left past a multiple of 8 one at a time. The same values in the same places: a rearrangement
    // of float32 values into float32 (no wider copy), where Pack's scalar loop read each value by a strided load
    // (timed on a float32 model's prompt products on one core, B packed once a panel for all of k, the packing alone:
    // the strided loop took longer).
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PackRows16(float* rows, long ldb, int kc, float* packed)
    {
        int kk = 0;
        for (; kk + 8 <= kc; kk += 8)
        {
            for (int half = 0; half < 2; half++)
            {
                float* r = rows + (8 * half) * ldb + kk;
                var r0 = Avx.LoadVector256(r);
                var r1 = Avx.LoadVector256(r + ldb);
                var r2 = Avx.LoadVector256(r + 2 * ldb);
                var r3 = Avx.LoadVector256(r + 3 * ldb);
                var r4 = Avx.LoadVector256(r + 4 * ldb);
                var r5 = Avx.LoadVector256(r + 5 * ldb);
                var r6 = Avx.LoadVector256(r + 6 * ldb);
                var r7 = Avx.LoadVector256(r + 7 * ldb);
                var t0 = Avx.UnpackLow(r0, r1);
                var t1 = Avx.UnpackHigh(r0, r1);
                var t2 = Avx.UnpackLow(r2, r3);
                var t3 = Avx.UnpackHigh(r2, r3);
                var t4 = Avx.UnpackLow(r4, r5);
                var t5 = Avx.UnpackHigh(r4, r5);
                var t6 = Avx.UnpackLow(r6, r7);
                var t7 = Avx.UnpackHigh(r6, r7);
                var u0 = Avx.Shuffle(t0, t2, 0x44);
                var u1 = Avx.Shuffle(t0, t2, 0xEE);
                var u2 = Avx.Shuffle(t1, t3, 0x44);
                var u3 = Avx.Shuffle(t1, t3, 0xEE);
                var u4 = Avx.Shuffle(t4, t6, 0x44);
                var u5 = Avx.Shuffle(t4, t6, 0xEE);
                var u6 = Avx.Shuffle(t5, t7, 0x44);
                var u7 = Avx.Shuffle(t5, t7, 0xEE);
                float* to = packed + kk * 16 + 8 * half;
                Avx.Store(to, Avx.Permute2x128(u0, u4, 0x20));
                Avx.Store(to + 16, Avx.Permute2x128(u1, u5, 0x20));
                Avx.Store(to + 32, Avx.Permute2x128(u2, u6, 0x20));
                Avx.Store(to + 48, Avx.Permute2x128(u3, u7, 0x20));
                Avx.Store(to + 64, Avx.Permute2x128(u0, u4, 0x31));
                Avx.Store(to + 80, Avx.Permute2x128(u1, u5, 0x31));
                Avx.Store(to + 96, Avx.Permute2x128(u2, u6, 0x31));
                Avx.Store(to + 112, Avx.Permute2x128(u3, u7, 0x31));
            }
        }

        for (; kk < kc; kk++)
        {
            for (int j = 0; j < 16; j++)
            {
                packed[kk * 16 + j] = rows[j * ldb + kk];
            }
        }
    }

    // Pack for a B of another type: each row's run of columns (or, transposed, each column's run of k) read through the
    // type into the packed block (zeros past the columns), the same layout as Pack's.
    private static void PackTyped(IElementType type, float* words, long matrix, long ldb, bool transB, int k0, int kc, int j0, int columns, int panel, float* packed,
        float* temp)
    {
        if (transB)
        {
            float* column = temp + Math.Max(1, type.Description.UnitValues) + BlockK + 32;
            for (int j = 0; j < columns; j++)
            {
                ReadRange(type, words, matrix + (j0 + j) * ldb + k0, kc, column, temp);
                for (int kk = 0; kk < kc; kk++)
                {
                    packed[kk * panel + j] = column[kk];
                }
            }
        }
        else
        {
            for (int kk = 0; kk < kc; kk++)
            {
                ReadRange(type, words, matrix + (k0 + kk) * ldb + j0, columns, packed + kk * panel, temp);
            }
        }

        for (int kk = 0; kk < kc; kk++)
        {
            for (int j = columns; j < panel; j++)
            {
                packed[kk * panel + j] = 0f;
            }
        }
    }

    // Six rows by two vectors of columns: c += a · b, each term fused in k's order.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Tile<TV, TF>(float* a0, float* a1, float* a2, float* a3, float* a4, float* a5, nint step, float* packed, int kc, float* c, nint ldc)
        where TV : unmanaged where TF : struct, IFloats<TV>
    {
        int w = TF.Count;
        TV c00 = TF.Load(c), c01 = TF.Load(c + w), c10 = TF.Load(c + ldc), c11 = TF.Load(c + ldc + w), c20 = TF.Load(c + 2 * ldc), c21 = TF.Load(c + 2 * ldc + w);
        TV c30 = TF.Load(c + 3 * ldc), c31 = TF.Load(c + 3 * ldc + w), c40 = TF.Load(c + 4 * ldc), c41 = TF.Load(c + 4 * ldc + w);
        TV c50 = TF.Load(c + 5 * ldc), c51 = TF.Load(c + 5 * ldc + w);
        nint at = 0;
        for (int kk = 0; kk < kc; kk++, at += step)
        {
            float* p = packed + kk * 2 * w;
            TV b0 = TF.Load(p), b1 = TF.Load(p + w);
            TV x = TF.All(a0[at]);
            c00 = TF.Fma(x, b0, c00);
            c01 = TF.Fma(x, b1, c01);
            x = TF.All(a1[at]);
            c10 = TF.Fma(x, b0, c10);
            c11 = TF.Fma(x, b1, c11);
            x = TF.All(a2[at]);
            c20 = TF.Fma(x, b0, c20);
            c21 = TF.Fma(x, b1, c21);
            x = TF.All(a3[at]);
            c30 = TF.Fma(x, b0, c30);
            c31 = TF.Fma(x, b1, c31);
            x = TF.All(a4[at]);
            c40 = TF.Fma(x, b0, c40);
            c41 = TF.Fma(x, b1, c41);
            x = TF.All(a5[at]);
            c50 = TF.Fma(x, b0, c50);
            c51 = TF.Fma(x, b1, c51);
        }

        TF.Store(c, c00);
        TF.Store(c + w, c01);
        TF.Store(c + ldc, c10);
        TF.Store(c + ldc + w, c11);
        TF.Store(c + 2 * ldc, c20);
        TF.Store(c + 2 * ldc + w, c21);
        TF.Store(c + 3 * ldc, c30);
        TF.Store(c + 3 * ldc + w, c31);
        TF.Store(c + 4 * ldc, c40);
        TF.Store(c + 4 * ldc + w, c41);
        TF.Store(c + 5 * ldc, c50);
        TF.Store(c + 5 * ldc + w, c51);
    }
}
