// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;

namespace Idrak.Gpu.Cuda;

// Operands kept as their checkpoint stores them (a bfloat16 or float16 checkpoint's biases, layer norms' gains and shifts,
// groups' scales and shifts, convolutions' filters): the float32 operands' kernels read float32 words, so such an operand
// would be misread there. An operand of a per-element type (DescribedPlan.ElementRead, from the description alone) runs
// the same kernels generated with its load replaced by its element read (PtxKernels.StoredOperands: made float32 in
// registers where the kernel uses it, never staged wider), a module of its type's own held by the type's plan
// (CudaTypePlan.OnDevice.Operands). Two stored operands of one operation are read by one module where their descriptions
// are one; an operation whose stored operands the device does not read so goes to the host's, its operands moved as
// stored (HostCall), never widened.
internal sealed unsafe partial class CudaBackend
{
    // The kernels of PtxKernels.StoredOperands for one type; Loaded false: none (the type not read so, or the module did
    // not load). Filters: the convolutions' (the type's zero bits read as +0: PtxKernels.StoredFilters).
    private sealed record StoredOperandFunctions(bool Loaded, CudaFunction?[] Functions)
    {
        public static readonly StoredOperandFunctions None = new(false, []);

        public CudaFunction? AddRow => Functions[0];

        public CudaFunction? BiasGelu => Functions[1];

        public CudaFunction? LayerNorm => Functions[2];

        public CudaFunction? GroupScale => Functions[3];

        public CudaFunction? GruCell => Functions[4];

        public CudaFunction? MatMul => Functions[5];

        // The register-blocked products by a stored B (the float32 product's tiles, B read through its type).
        public CudaFunction? Gemm128 => Functions[6];

        public CudaFunction? Gemm64 => Functions[7];

        // The register-tiled products by a stored B, a tile shape each (PtxKernels.GemmTiles).
        public CudaFunction? Tiled(int shape) => Functions[8 + shape];

        public bool Filters => Functions.Length > PtxKernels.StoredVectorKernels;

        public CudaFunction? Depthwise => Functions[12];

        public CudaFunction? DepthwiseInput => Functions[13];

        // The implicit products: the forward pass's and the input gradient's, blocked or tiled.
        public CudaFunction? Product(int pass, bool blocked) => Functions[pass == ConvolutionShapes.Forward ? (blocked ? 14 : 15) : (blocked ? 16 : 17)];
    }

    // The stored operands' kernels of `s`'s type: null for float32's own words (the module's own kernels read them), else
    // its type's (Loaded false where the device does not read it so).
    private StoredOperandFunctions? StoredOperands(Storage s)
    {
        if (!s.Typed || s.Type.Native == NativeKind.Float32)
        {
            return null;
        }

        var kept = Kept(CudaTypePlan.Of(s.Description!));
        return kept.OperandsLoaded ? (StoredOperandFunctions)kept.Operands! : LoadStoredOperands(s.Description!, kept);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private StoredOperandFunctions LoadStoredOperands(TypeDescription description, CudaTypePlan.OnDevice kept)
    {
        lock (_typedLock)
        {
            if (kept.OperandsLoaded)
            {
                return (StoredOperandFunctions)kept.Operands!;
            }

            var functions = StoredOperandFunctions.None;
            if (DescribedPlan.ElementRead(description) is { } read)
            {
                string moduleName = PtxKernels.StoredOperandsName(description);
                if (LoadModuleText(moduleName, Ptx(header => PtxKernels.StoredOperands(header, read, _shapes)), out string? reason) is { } loaded)
                {
                    using var quiet = DeviceException.Handled();
                    try
                    {
                        int count = PtxKernels.StoredFilters(read) ? PtxKernels.StoredOperandKernels.Length : PtxKernels.StoredVectorKernels;
                        var made = new CudaFunction?[count];
                        for (int i = 0; i < count; i++)
                        {
                            var (name, parameters) = PtxKernels.StoredOperandKernels[i];
                            made[i] = loaded.Function(name, parameters, 0, -1);
                        }

                        functions = new StoredOperandFunctions(true, made);
                    }
                    catch (CudaException e)
                    {
                        reason = $"{moduleName}: {e.Message}";
                    }
                }

                if (!functions.Loaded)
                {
                    KeepFailure($"{moduleName}: the stored operands' kernels did not load: {reason}");
                }
            }

            kept.KeepOperands(functions);
            return functions;
        }
    }

    // The kernels of an operation's two stored operands (either may be null or float32's own): their type's, where every
    // stored one is of one description and its kernels loaded; Loaded false otherwise (the host's then); null where
    // neither is stored.
    private StoredOperandFunctions? StoredPair(Storage? first, Storage? second)
    {
        var a = first is null ? null : StoredOperands(first);
        var b = second is null ? null : StoredOperands(second);
        if (a is null || b is null)
        {
            return a ?? b;
        }

        return Equals(first!.Description, second!.Description) ? a : StoredOperandFunctions.None;
    }

    // The flags of a pair's stored operands: the first's and the second's bits (PtxKernels.StoredFirst, StoredSecond).
    private static int StoredFlags(Storage? first, Storage? second) =>
        (first is not null && first.Typed && first.Type.Native != NativeKind.Float32 ? PtxKernels.StoredFirst : 0)
        | (second is not null && second.Typed && second.Type.Native != NativeKind.Float32 ? PtxKernels.StoredSecond : 0);

    // c = a · B (or a · Bᵀ) over a B kept as stored (a recurrent layer's weights; the input's gradient through a frozen
    // weight of a type read a value at a time, Linear.Stored): the register-blocked product where it takes the shape
    // (StoredTiles), else its type's kernel a thread an output, else the host's (whose product reads it in registers).
    // Each adds an output's k terms in order from 0, one fused multiply-add a term: the same bits. False where B is
    // float32's own words.
    private bool StoredProduct(Storage a, Storage b, Storage c, int batch, int m, int n, int k, bool transA, bool transB, float beta)
    {
        if (StoredOperands(b) is not { } stored)
        {
            return false;
        }

        if (stored.Loaded && StoredTiles(stored, a, b, c, batch, m, n, k, transA, transB, beta))
        {
            return true;
        }

        long outputs = (long)batch * m * n;
        if (!stored.Loaded || transA || beta != 0f || outputs > int.MaxValue || (long)batch * k * Math.Max(m, n) > int.MaxValue)
        {
            using var h = new HostCall(this, Idrak.Abstraction.Operations.Ops.BatchedMatMul);
            Idrak.Abstraction.Devices.Cpu.CpuBackend.Instance.BatchedMatMul(h[a], h[b], h[c], batch, m, n, k, transA, transB, beta);
            return true;
        }

        Launch1D(stored.MatMul, (int)outputs, P(a), P(b), P(c), U(m), U(n), U(k), U(transB ? 1 : 0), U((int)outputs));
        return true;
    }

    /// <summary>Tests only: the stored B's tiles off (true: the thread-an-output kernel and the gradient kernel run).</summary>
    internal static bool StoredTilesOff { get; set; }

    /// <summary>Tests only: the stored B's candidate (64, 128, or a register-tiled shape's 1000 + 100 · shape + 1 where the shape takes it) instead of the measured one.</summary>
    internal static int? ForcedStoredTile { get; set; }

    // A product over a stored B by the register-blocked tiles (gemm128_f32, gemm64_f32 of the type's module: the float32
    // tiles' generator, B read through its type as it is staged): the operands' addresses, the shape, the batch.
    private readonly record struct StoredTileProduct(ulong A, ulong B, ulong C, int M, int N, int K, int Batch, bool TransA, bool TransB, float Beta);

    // The register-blocked product over a stored B where it takes the shape (as the float32 product's tiles: rows and
    // columns of 64 and more, a depth of 8 and more, within the device's grid). Its candidates, as the float32 product's:
    // gemm64_f32 and gemm128_f32 (64, 128), and where neither operand is transposed, one batch entry, n and k whole fours on
    // 16 bytes, the register-tiled shapes by their k splits (TiledCandidates: 1000 + 100 · shape + split count, each
    // split's sums in the partials, added in split order, then to c once where beta is not 0); the formula's tile from the
    // multiprocessors (128 where every one gets a block, else 64), then measured once per shape (TuneOp.FloatTile, a variant
    // of its own by the stored type's bytes), read without allocating once known. False where it does not take the shape.
    private bool StoredTiles(StoredOperandFunctions stored, Storage a, Storage b, Storage c, int batch, int m, int n, int k, bool transA, bool transB, float beta)
    {
        int maxGridY = _limits.MaxGridY > 0 ? _limits.MaxGridY : 65535, maxGridZ = _limits.MaxGridZ > 0 ? _limits.MaxGridZ : 65535;
        if (StoredTilesOff || stored.Gemm128 is null || stored.Gemm64 is null || m < 64 || n < 64 || k < 8 || batch <= 0 || batch > maxGridZ || (m + 63) / 64 > maxGridY)
        {
            return false;
        }

        long tiles128 = (long)((m + 127) / 128) * ((n + 127) / 128) * batch;
        int formula = tiles128 >= Math.Max(1, _multiprocessors) ? 128 : 64;
        var p = new StoredTileProduct(P(a), P(b), P(c), m, n, k, batch, transA, transB, beta);
        bool tiled = !transA && !transB && batch == 1 && n % 4 == 0 && k % 4 == 0 && ((p.A | p.B | p.C) & 15) == 0;
        Span<int> candidates = stackalloc int[2 + PtxKernels.GemmTiles.Length * SplitCountsLength];
        int count = 0;
        candidates[count++] = 64;
        candidates[count++] = 128;
        if (tiled)
        {
            count += TiledCandidates(stored, m, n, k, candidates[count..]);
        }

        var key = new TuneKey(TuneOp.FloatTile, 100 + 10 * (int)b.Type.ByteCount(1) + (transA ? 2 : 0) + (transB ? 1 : 0) + (tiled ? 4 : 0), TuneSizes.Class(m), n, k,
            TuneSizes.Class(batch), beta == 0f ? 0 : 1);
        int tile = ForcedStoredTile ?? 0;
        if (tile == 0 && !TryTuned(key, candidates[..count], formula, out tile))
        {
            tile = MeasureStoredTile(stored, key, candidates[..count].ToArray(), formula, p);
        }

        LaunchStoredTile(stored, p, tile, p.C, _profile is not null ? 2.0 * m * n * k * batch : 0);   // the profile's rate for the product's kernel
        return true;
    }

    // Measures the tile into c (written again by the launch after), or with beta != 0 into scratch memory (the formula's
    // tile when there is no room for it), as the float32 product's.
    private int MeasureStoredTile(StoredOperandFunctions stored, TuneKey key, int[] candidates, int formula, StoredTileProduct p)
    {
        if (p.Beta == 0f)
        {
            return Tune(key, candidates, GemmTileAt(formula), t => LaunchStoredTile(stored, p, t, p.C), cold: true);
        }

        int tile = formula;
        WithScratch((long)p.Batch * p.M * p.N, scratch => tile = Tune(key, candidates, GemmTileAt(formula), t => LaunchStoredTile(stored, p, t, scratch), cold: true));
        return tile;
    }

    // The register-tiled shapes' candidates over a stored B for c [m, n] of depth k, into `into` (returns how many): each
    // shape of the type's module within the device's grid, by its k splits (1000 + 100 · shape + split count) as the
    // float32 product's (FloatTiled): whole steps of 8 a split, two at least, up to four waves of blocks on the device's
    // multiprocessors and the grid's z, the partials ([splits, m, n]) within what one launch addresses.
    private int TiledCandidates(StoredOperandFunctions stored, int m, int n, int k, Span<int> into)
    {
        int maxGridY = _limits.MaxGridY > 0 ? _limits.MaxGridY : 65535, maxGridZ = _limits.MaxGridZ > 0 ? _limits.MaxGridZ : 65535;
        Span<int> splits = stackalloc int[SplitCountsLength];
        int count = 0, steps = (k + 7) / 8;
        long outputs = Math.Max(1L, (long)m * n);
        for (int shape = 0; shape < PtxKernels.GemmTiles.Length; shape++)
        {
            var (rows, columns) = PtxKernels.GemmTiles[shape];
            if (stored.Tiled(shape) is null || (m + rows - 1) / rows > maxGridY)
            {
                continue;
            }

            long tiles = (long)((m + rows - 1) / rows) * ((n + columns - 1) / columns);
            long most = Math.Min(Math.Min(4L * Math.Max(1, _multiprocessors) / Math.Max(1, tiles), Math.Min(64, steps / 2)), Math.Min(maxGridZ, int.MaxValue / outputs));
            int splitCount = SplitCounts((int)Math.Max(1, most), splits);
            for (int i = 0; i < splitCount; i++)
            {
                into[count++] = 1000 + 100 * shape + splits[i];
            }
        }

        return count;
    }

    // One candidate: gemm64_f32 or gemm128_f32 (64, 128), or a register-tiled shape by its k splits (1000 + 100 · shape +
    // split count): unsplit, into the target (y · beta + sum); split, each split's sums into the partials, then added in
    // split order into the target (split_sum_parts where beta is 0, else split_add_parts: target · beta + their sum).
    // `flops`: the profile's rate for its product kernel (LaunchSettings.Flops).
    private void LaunchStoredTile(StoredOperandFunctions stored, in StoredTileProduct p, int tile, ulong target, double flops = 0)
    {
        if (tile >= 1000)
        {
            int shape = (tile - 1000) / 100, wanted = Math.Max(1, (tile - 1000) % 100);
            var (rows, columns) = PtxKernels.GemmTiles[shape];
            int steps = (p.K + 7) / 8, per = (steps + wanted - 1) / wanted * 8, used = (p.K + per - 1) / per;
            long mn = (long)p.M * p.N;
            ulong parts = used == 1 ? target : P(_splitPartials.Get(this, checked((int)(used * mn))));
            Launch(new LaunchSettings(Flops: flops), stored.Tiled(shape), (uint)((p.N + columns - 1) / columns), (uint)((p.M + rows - 1) / rows), (uint)used, 256, 1,
                p.A, p.B, parts, U(p.M), U(p.N), U(p.K), F(p.Beta), U(per), used == 1 ? 0UL : (ulong)mn);
            if (used > 1)
            {
                uint blocks = (uint)((mn + 255) / 256);
                if (p.Beta == 0f)
                {
                    Launch(SplitSum(), blocks, 1, 256, 1, parts, target, U((int)mn), U(used));
                }
                else
                {
                    Launch(SplitAdd(), blocks, 1, 256, 1, parts, target, U((int)mn), U(used), F(p.Beta));
                }
            }

            return;
        }

        var settings = new LaunchSettings(Flops: flops);
        Launch(settings, tile == 128 ? stored.Gemm128 : stored.Gemm64, (uint)((p.N + tile - 1) / tile), (uint)((p.M + tile - 1) / tile), (uint)p.Batch, PtxKernels.GemmThreads, 1,
            p.A, p.B, target, U(p.M), U(p.N), U(p.K), U(p.TransA ? 1 : 0), U(p.TransB ? 1 : 0), F(p.Beta), (ulong)p.M * (ulong)p.K, (ulong)p.K * (ulong)p.N,
            (ulong)p.M * (ulong)p.N);
    }

    // y = x + v a row (or gelu of it) over a bias kept as stored: its type's kernel, else the host's. False where v is
    // float32's own words (the module's kernel runs).
    private bool StoredRowVector(Storage x, Storage v, Storage y, int rows, int cols, bool gelu)
    {
        if (StoredOperands(v) is not { } stored)
        {
            return false;
        }

        if (!stored.Loaded)
        {
            if (gelu)
            {
                base.BiasGeluKernel(x, v, y, rows * cols, cols);
            }
            else
            {
                base.AddRowVectorKernel(x, v, y, rows, cols);
            }

            return true;
        }

        int n = rows * cols;
        Launch1D(gelu ? stored.BiasGelu : stored.AddRow, n, P(x), P(v), P(y), U(cols), U(n));
        return true;
    }
}
