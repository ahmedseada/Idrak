// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// Matrix products: the float32 product tiled through workgroup memory, and the packed weight products (int8, int4,
// bfloat16) with their expansions to float.
internal static partial class VulkanKernels
{
    private static IEnumerable<(string, Func<SpirvKernel>)> MatMulKernels()
    {
        // The tiled float32 products: register-blocked (4 × 4 outputs per invocation) and one output per invocation, for
        // workgroups of side × side invocations (side = MatSide(width)); the backend measures which (or the small kernel)
        // is fastest per shape.
        yield return ("batched_matmul", BatchedMatMul);
        yield return ("batched_matmul_tile", BatchedMatMulTile);
        yield return ("batched_matmul_staged", BatchedMatMulStaged);

        // batched_matmul for small products (attention heads, few rows): one invocation per output, no workgroup memory or
        // barriers; any number of groups (grid stride over batch · m · n).
        yield return ("batched_matmul_small", () =>
        {
            var k = new KernelBuilder("batched_matmul_small", Block);
            var (a, b, c) = (k.Buffer("a"), k.Buffer("b"), k.Buffer("c"));
            var (batch, m, n, depth) = (k.PushInt("batch"), k.PushInt("m"), k.PushInt("n"), k.PushInt("k"));
            var (transA, transB, beta) = (k.PushInt("transA"), k.PushInt("transB"), k.PushFloat("beta"));
            var (ta, tb) = (transA.Ne(0), transB.Ne(0));
            Grid(k, batch * m * n, o =>
            {
                var (bi, rest) = (o / (m * n), o % (m * n));
                var (row, col) = (rest / n, rest % n);
                var aBase = bi * m * depth;
                var bBase = bi * depth * n;
                // op(a)[row, kk] = a[aBase + aStart + kk · aStep]; op(b)[kk, col] = b[bBase + bStart + kk · bStep].
                var (aStart, aStep) = (k.Select(ta, row, row * depth), k.Select(ta, m, k.Int(1)));
                var (bStart, bStep) = (k.Select(tb, col * depth, col), k.Select(tb, k.Int(1), n));
                var acc = k.Local(0f);
                k.For(k.Int(0), depth, 1, kk => acc.V = k.Fma(a[aBase + aStart + kk * aStep], b[bBase + bStart + kk * bStep], acc.V));
                k.If(beta.Eq(0), () => c[o] = acc.V, () => c[o] = k.Fma(beta, c[o], acc.V));
            });
            return k.Build();
        });

        // The packed weight products y[m, n] = x[m, k] · w[k, n], w read from its packed words (see PackedGemv): for
        // each format, one kernel per row block (1, 2, 4 or 8 rows of x per workgroup), and the pass adding the
        // partial sums of split-k dispatches.
        foreach (var format in new[] { PackedFormat.Int8, PackedFormat.Int4, PackedFormat.BFloat16 })
        {
            foreach (int rows in GemvRowBlocks)
            {
                foreach (int words in GemvWordCounts)
                {
                    string name = GemvName(format, rows, words);
                    yield return (name, () => PackedGemv(name, format, rows, words));
                }
            }
        }

        // y[i] = Σ_s part[s, i] over the splits in their pairwise tree (· scales[i % n] for int8): one invocation per output.
        yield return ("gemv_reduce", () => GemvReduce("gemv_reduce", scaled: false));
        yield return ("int8_gemv_reduce", () => GemvReduce("int8_gemv_reduce", scaled: true));

        // y[i] = y[i] · scales[i % n], the product rounded on its own (int8's column scales on finished sums).
        yield return ("scale_columns", () =>
        {
            var k = new KernelBuilder("scale_columns", Block);
            var (scales, y) = (k.Buffer("scales"), k.Buffer("y"));
            var (count, n) = (k.PushInt("count"), k.PushInt("n"));
            Grid(k, count, i => y[i] = k.MulRounded(y[i], scales[i % n]));
            return k.Build();
        });

        // w[i] = the int8 weight of row r, column j times its column's scale; with unscaled ≠ 0 the weight alone (the
        // prompt-sized products' expanded weights: int8's column scales multiply the finished sums, as the packed kernels do).
        yield return ("int8_dequantize", () =>
        {
            var k = new KernelBuilder("int8_dequantize", Block);
            var (q, scales, w) = (k.Buffer("q"), k.Buffer("scales"), k.Buffer("w"));
            var (rows, n, unscaled) = (k.PushInt("k"), k.PushInt("n"), k.PushInt("unscaled"));
            Grid(k, rows * n, i =>
            {
                var (r, j) = (i / n, i % n);
                var v = Int8At(k, q, r * ((n + 3) / 4), j);
                w[i] = k.Select(unscaled.Ne(0), v, k.MulRounded(v, scales[j]));
            });
            return k.Build();
        });

        yield return ("int4_dequantize", () =>
        {
            var k = new KernelBuilder("int4_dequantize", Block);
            var (q, scales, w) = (k.Buffer("q"), k.Buffer("scales"), k.Buffer("w"));
            var (rows, n) = (k.PushInt("k"), k.PushInt("n"));
            Grid(k, rows * n, i =>
            {
                var (r, j) = (i / n, i % n);
                var words = (n + 7) / 8;
                w[i] = Int4At(k, q, r * words, j) * scales[r / 32 * (words * 8) + j];
            });
            return k.Build();
        });

        yield return ("bf16_dequantize", () =>
        {
            var k = new KernelBuilder("bf16_dequantize", Block);
            var (packed, w) = (k.Buffer("packed"), k.Buffer("w"));
            var (rows, n) = (k.PushInt("k"), k.PushInt("n"));
            Grid(k, rows * n, i =>
            {
                var (r, j) = (i / n, i % n);
                w[i] = BFloat16At(k, packed, r * ((n + 1) / 2) + (j >> 1), j);
            });
            return k.Build();
        });

        // w[i] = the IEEE half of column j in row r widened (exact: see Float16At).
        yield return ("f16_dequantize", () =>
        {
            var k = new KernelBuilder("f16_dequantize", Block);
            var (packed, w) = (k.Buffer("packed"), k.Buffer("w"));
            var (rows, n) = (k.PushInt("k"), k.PushInt("n"));
            Grid(k, rows * n, i =>
            {
                var (r, j) = (i / n, i % n);
                w[i] = Float16At(k, packed, r * ((n + 1) / 2) + (j >> 1), j);
            });
            return k.Build();
        });

        // Word i of packed = x[2i], x[2i + 1] rounded to bfloat16 (to nearest, ties to even; low half first; 0 past n).
        yield return ("bf16_pack", () =>
        {
            var k = new KernelBuilder("bf16_pack", Block);
            var (x, packed) = (k.Buffer("x"), k.Buffer("packed"));
            var n = k.PushInt("n");
            Grid(k, (n + 1) / 2, i =>
            {
                var low = RoundBFloat16(k, x[2 * i], packNaN: true);
                var high = k.Local(k.UInt(0));
                k.If(2 * i + 1 < n, () => high.V = RoundBFloat16(k, x[2 * i + 1], packNaN: true));
                packed[i] = (low | high.V << 16).AsFloat();
            });
            return k.Build();
        });
    }

    /// <summary>
    /// Side of the square workgroup of the tiled products for a width: the largest power of two whose square is at most
    /// the width (16 for 256 invocations, 8 for 64 or 128).
    /// </summary>
    public static int MatSide(int width)
    {
        int side = 1;
        while ((side * 2) * (side * 2) <= width)
        {
            side *= 2;
        }

        return side;
    }

    /// <summary>Outputs along each side an invocation of <c>batched_matmul</c> keeps (4 × 4): its block of c is 4 · side.</summary>
    public const int MatPer = 4;

    // Rows of k staged per step of batched_matmul.
    private const int MatDepth = 16;

    // c = op(a) · op(b) + beta · c for batch contiguous triples; a [m, k] (transA: stored [k, m]), b [k, n] (transB: [n, k]).
    // A workgroup of S × S invocations (S = MatSide(width), 16 for 256) computes one T × T block of c, T = 4S:
    // invocation (tx, ty) = (i % S, i / S) keeps the 4 × 4 outputs (ty + S r, tx + S s) in registers. Per step of 16
    // along k, the workgroup stages op(a)[T × 16] and op(b)[16 × T] in workgroup memory (each invocation loading 64 / S
    // elements of each, consecutive invocations reading consecutive addresses of a and b, transposed or not; zeros
    // outside), then each invocation reads 4 + 4 staged values per k for 16 multiply-adds. Every output adds its k terms
    // in order. beta = 0 writes the product without reading c (whatever c held).
    //
    // Workgroup memory: tileA[kk · (T + 1) + r] and tileB[kk · (T + 1) + col] (rows padded by one: the stores along k
    // and the reads along m or n fall in different banks) are written only between the barrier ending the previous
    // step's reads and the barrier before this step's reads, each element by exactly one invocation.
    private static SpirvKernel BatchedMatMul()
    {
        int side = MatSide(Block), threads = side * side, Per = MatPer, tileEdge = Per * side, stride = tileEdge + 1;
        int sideShift = System.Numerics.BitOperations.Log2((uint)side), edgeShift = System.Numerics.BitOperations.Log2((uint)tileEdge);
        var k = new KernelBuilder("batched_matmul", threads);
        var (a, b, c) = (k.Buffer("a"), k.Buffer("b"), k.Buffer("c"));
        var (batch, m, n, depth) = (k.PushInt("batch"), k.PushInt("m"), k.PushInt("n"), k.PushInt("k"));
        var (transA, transB, beta) = (k.PushInt("transA"), k.PushInt("transB"), k.PushFloat("beta"));
        var tileA = k.Shared("tileA", MatDepth * stride);
        var tileB = k.Shared("tileB", MatDepth * stride);
        var tid = k.LocalX;
        var (tx, ty) = (tid & (side - 1), tid >> sideShift);
        var (ta, tb) = (transA.Ne(0), transB.Ne(0));
        var rowBase = k.GroupY * tileEdge;
        var colBase = k.GroupX * tileEdge;
        var acc = new Var[Per * Per];
        for (int i = 0; i < acc.Length; i++)
        {
            acc[i] = k.Local(ScalarKind.Float);
        }

        // Where invocation tid's p-th element of each staged tile comes from: (r, kk) of op(a), (kk, col) of op(b).
        // Untransposed a and transposed b are read along k (16 consecutive invocations per row), the others along m or n.
        var loads = new (Val R, Val KA, Val Col, Val KB)[tileEdge * MatDepth / threads];
        for (int p = 0; p < loads.Length; p++)
        {
            var l = tid + p * threads;
            loads[p] = (k.Select(ta, l & (tileEdge - 1), l >> 4), k.Select(ta, l >> edgeShift, l & (MatDepth - 1)),
                k.Select(tb, l >> 4, l & (tileEdge - 1)), k.Select(tb, l & (MatDepth - 1), l >> edgeShift));
        }

        k.For(k.GroupZ, batch, bi =>
        {
            var aBase = bi * m * depth;
            var bBase = bi * depth * n;
            foreach (var v in acc)
            {
                v.V = k.Float(0f);
            }

            k.For(k.Int(0), depth, MatDepth, t =>
            {
                foreach (var (r, ka, col, kb) in loads)
                {
                    var (row, kka) = (rowBase + r, t + ka);
                    var va = k.Local(0f);
                    k.If((row < m) & (kka < depth), () => va.V = a[aBase + k.Select(ta, kka * m + row, row * depth + kka)]);
                    tileA[ka * stride + r] = va.V;
                    var (column, kkb) = (colBase + col, t + kb);
                    var vb = k.Local(0f);
                    k.If((kkb < depth) & (column < n), () => vb.V = b[bBase + k.Select(tb, column * depth + kkb, kkb * n + column)]);
                    tileB[kb * stride + col] = vb.V;
                }

                k.Barrier();
                var sums = acc.Select(v => v.V).ToArray();
                for (int e = 0; e < MatDepth; e++)
                {
                    var av = new Val[Per];
                    var bv = new Val[Per];
                    for (int i = 0; i < Per; i++)
                    {
                        av[i] = tileA[k.Int(e * stride + side * i) + ty];
                        bv[i] = tileB[k.Int(e * stride + side * i) + tx];
                    }

                    for (int i = 0; i < Per; i++)
                    {
                        for (int j = 0; j < Per; j++)
                        {
                            sums[i * Per + j] = k.Fma(av[i], bv[j], sums[i * Per + j]);
                        }
                    }
                }

                for (int i = 0; i < acc.Length; i++)
                {
                    acc[i].V = sums[i];
                }

                k.Barrier();
            });

            for (int i = 0; i < Per; i++)
            {
                for (int j = 0; j < Per; j++)
                {
                    var (row, col, value) = (rowBase + ty + side * i, colBase + tx + side * j, acc[i * Per + j]);
                    k.If((row < m) & (col < n), () =>
                    {
                        var o = bi * m * n + row * n + col;
                        k.If(beta.Eq(0), () => c[o] = value.V, () => c[o] = k.Fma(beta, c[o], value.V));
                    });
                }
            }
        }, k.GroupsZ);
        return k.Build();
    }

    // batched_matmul with one output per invocation: each S × S workgroup (S = MatSide(width)) computes one S × S block of
    // c, staging S × S tiles of a and b in workgroup memory (fewer registers, more workgroups: better where the blocks of
    // batched_matmul are too few or too large for the device).
    //
    // Loads are coalesced for every layout (rule 83): consecutive invocations (tx) read consecutive addresses, along k for
    // untransposed a and transposed b, along m or n for the others; the tiles are stored transposed where the load was, so
    // the multiply-adds read them alike. Every output adds its k terms in order, as before.
    //
    // Workgroup memory: tileA[r · (S + 1) + kk] (op(a)'s row r, step column kk) and tileB[kk · (S + 1) + col] (rows padded
    // by one: a transposed store's column falls in different banks), each element written by exactly one invocation,
    // between the barrier ending the previous step's reads and the barrier before this step's reads.
    private static SpirvKernel BatchedMatMulTile()
    {
        int side = MatSide(Block), stride = side + 1;
        var k = new KernelBuilder("batched_matmul_tile", side, side);
        var (a, b, c) = (k.Buffer("a"), k.Buffer("b"), k.Buffer("c"));
        var (batch, m, n, depth) = (k.PushInt("batch"), k.PushInt("m"), k.PushInt("n"), k.PushInt("k"));
        var (transA, transB, beta) = (k.PushInt("transA"), k.PushInt("transB"), k.PushFloat("beta"));
        var tileA = k.Shared("tileA", side * stride);
        var tileB = k.Shared("tileB", side * stride);
        var (tx, ty) = (k.LocalX, k.LocalY);
        var (ta, tb) = (transA.Ne(0), transB.Ne(0));
        var (rowBase, colBase) = (k.GroupY * side, k.GroupX * side);
        var row = rowBase + ty;
        var col = colBase + tx;
        // Invocation (tx, ty) loads op(a)[rowBase + aR, t + aK] and op(b)[t + bK, colBase + bC]: tx runs along the stored rows.
        var (aR, aK) = (k.Select(ta, tx, ty), k.Select(ta, ty, tx));
        var (bK, bC) = (k.Select(tb, tx, ty), k.Select(tb, ty, tx));
        var (aAt, bAt) = (aR * stride + aK, bK * stride + bC);
        k.For(k.GroupZ, batch, bi =>
        {
            var aBase = bi * m * depth;
            var bBase = bi * depth * n;
            var acc = k.Local(0f);
            k.For(k.Int(0), depth, side, t =>
            {
                // tileA[r, kk] = op(a)[rowBase + r, t + kk]; tileB[kk, j] = op(b)[t + kk, colBase + j]; zeros outside.
                var (aRow, ka) = (rowBase + aR, t + aK);
                var va = k.Local(0f);
                k.If((aRow < m) & (ka < depth), () => va.V = a[aBase + k.Select(ta, ka * m + aRow, aRow * depth + ka)]);
                tileA[aAt] = va.V;
                var (kb, bCol) = (t + bK, colBase + bC);
                var vb = k.Local(0f);
                k.If((kb < depth) & (bCol < n), () => vb.V = b[bBase + k.Select(tb, bCol * depth + kb, kb * n + bCol)]);
                tileB[bAt] = vb.V;
                k.Barrier();
                var sum = acc.V;
                for (int e = 0; e < side; e++)
                {
                    sum = k.Fma(tileA[ty * stride + e], tileB[k.Int(e * stride) + tx], sum);
                }

                acc.V = sum;
                k.Barrier();
            });
            k.If((row < m) & (col < n), () =>
            {
                var o = bi * m * n + row * n + col;
                k.If(beta.Eq(0), () => c[o] = acc.V, () => c[o] = k.Fma(beta, c[o], acc.V));
            });
        }, k.GroupsZ);
        return k.Build();
    }

    /// <summary>
    /// Terms of k <c>batched_matmul_staged</c> holds in workgroup memory at a time: as many as the width's memory
    /// (<see cref="SharedBytesBound"/>) has room for, a power of two.
    /// </summary>
    public static int MatStage(int width) => 1 << System.Numerics.BitOperations.Log2((uint)(SharedBytesBound(width) / (2 * sizeof(float) * MatSide(width))));

    // batched_matmul_tile for long sums: the same S × S outputs a workgroup, an invocation each, adding the same terms in the
    // same order, but MatStage(width) of them staged at a time instead of S, and the next ones on their way while a stage is
    // added up: the workgroup waits for the memory once a stage (a 1 × 4 × 8192 product is one workgroup, whatever the device).
    // Consecutive invocations read consecutive addresses, transposed or not (rule 83).
    //
    // Workgroup memory: tileA[row · stage + term], and tileB four terms of a column side by side, then the next column's (one
    // load where the driver joins them, neighbouring columns in different banks); each element written by one invocation,
    // between the barrier after the stage before was read and the one before this stage is.
    private static SpirvKernel BatchedMatMulStaged()
    {
        int side = MatSide(Block), threads = side * side, stage = MatStage(Block);
        int sideShift = System.Numerics.BitOperations.Log2((uint)side), stageShift = System.Numerics.BitOperations.Log2((uint)stage);
        var k = new KernelBuilder("batched_matmul_staged", threads);
        var (a, b, c) = (k.Buffer("a"), k.Buffer("b"), k.Buffer("c"));
        var (batch, m, n, depth) = (k.PushInt("batch"), k.PushInt("m"), k.PushInt("n"), k.PushInt("k"));
        var (transA, transB, beta) = (k.PushInt("transA"), k.PushInt("transB"), k.PushFloat("beta"));
        var tileA = k.Shared("tileA", side * stage);
        var tileB = k.Shared("tileB", side * stage);
        var tid = k.LocalX;
        var (tx, ty) = (tid & (side - 1), tid >> sideShift);
        var (ta, tb) = (transA.Ne(0), transB.Ne(0));
        var (rowBase, colBase) = (k.GroupY * side, k.GroupX * side);
        var (row, col) = (rowBase + ty, colBase + tx);

        // The invocation's p-th value of each stage: along k for a as stored and b transposed (`stage` consecutive invocations
        // a line), across the lines for the others.
        var loads = new (Val R, Val KA, Val Col, Val KB, Var A, Var B)[stage / side];
        for (int p = 0; p < loads.Length; p++)
        {
            var l = tid + p * threads;
            var (line, term, cross, crossTerm) = (l >> stageShift, l & (stage - 1), l & (side - 1), l >> sideShift);
            loads[p] = (k.Select(ta, cross, line), k.Select(ta, crossTerm, term), k.Select(tb, line, cross), k.Select(tb, term, crossTerm),
                k.Local(ScalarKind.Float), k.Local(ScalarKind.Float));
        }

        k.For(k.GroupZ, batch, bi =>
        {
            var aBase = bi * m * depth;
            var bBase = bi * depth * n;
            var acc = k.Local(0f);
            void Load(Val from)
            {
                foreach (var (r, ka, across, kb, va, vb) in loads)
                {
                    var (line, term) = (rowBase + r, from + ka);
                    va.V = k.Float(0f);
                    k.If((line < m) & (term < depth), () => va.V = a[aBase + k.Select(ta, term * m + line, line * depth + term)]);
                    var (column, termB) = (colBase + across, from + kb);
                    vb.V = k.Float(0f);
                    k.If((termB < depth) & (column < n), () => vb.V = b[bBase + k.Select(tb, column * depth + termB, termB * n + column)]);
                }
            }

            Load(k.Int(0));
            k.For(k.Int(0), depth, stage, t =>
            {
                foreach (var (r, ka, across, kb, va, vb) in loads)
                {
                    tileA[r * stage + ka] = va.V;
                    tileB[(kb >> 2) * (4 * side) + 4 * across + (kb & 3)] = vb.V;
                }

                k.Barrier();
                Load(t + stage);
                k.If((row < m) & (col < n), () =>
                {
                    var sum = acc.V;
                    for (int e = 0; e < stage; e++)
                    {
                        sum = k.Fma(tileA[ty * stage + e], tileB[tx * 4 + ((e >> 2) * 4 * side + (e & 3))], sum);
                    }

                    acc.V = sum;
                });
                k.Barrier();
            });
            k.If((row < m) & (col < n), () =>
            {
                var o = bi * m * n + row * n + col;
                k.If(beta.Eq(0), () => c[o] = acc.V, () => c[o] = k.Fma(beta, c[o], acc.V));
            });
        }, k.GroupsZ);
        return k.Build();
    }

    /// <summary>The packed weight formats the products read.</summary>
    internal enum PackedFormat
    {
        Int8,
        Int4,
        BFloat16,
    }

    /// <summary>Rows of x one packed-product workgroup takes (the kernel variants; more rows run as several row blocks).</summary>
    public static readonly int[] GemvRowBlocks = [1, 2, 4, 8];

    /// <summary>
    /// Packed words (along n) one packed-product workgroup reads per row of k, the kernel variants: 32 (128 contiguous
    /// bytes) or 64; the rest of the workgroup's width is slices of k (width / words). The backend measures which is
    /// faster per shape.
    /// </summary>
    public static readonly int[] GemvWordCounts = [32, 64];

    /// <summary>Rows of k the chunk of each split of a packed product is a multiple of (one int4 scale group).</summary>
    public const int GemvChunkAlign = 32;

    /// <summary>The packed-product kernel for a format, a row block and words per row of k.</summary>
    public static string GemvName(PackedFormat format, int rows, int words) => format switch
    {
        PackedFormat.Int8 => "int8_gemv_",
        PackedFormat.Int4 => "int4_gemv_",
        _ => "bf16_gemv_",
    } + rows + (words == GemvWordCounts[0] ? "" : "_w" + words);

    /// <summary>Columns per packed word: 4 (int8), 8 (int4), 2 (bfloat16).</summary>
    public static int ColumnsPerWord(PackedFormat format) => format switch
    {
        PackedFormat.Int8 => 4,
        PackedFormat.Int4 => 8,
        _ => 2,
    };

    // y[r, j] = Σ_kk x[r, kk] · w(kk, j) for the packed formats, with the weights' layouts:
    //   int8: signed bytes, four per word along each row of k (⌈n / 4⌉ words, byte c = column 4w + c), one scale per
    //         column applied to the sum;
    //   int4: signed nibbles, eight per word (⌈n / 8⌉ words, nibble c = column 8w + c); w = nibble · scales[kk / 32, j]
    //         (scale rows of 8·⌈n / 8⌉ values per 32 rows of k), each weight scaled before its multiply-add;
    //   bfloat16: two per word (⌈n / 2⌉ words, the even column in the low half).
    // Grid: x = ⌈words / L⌉ column blocks, y = splits of k, z = ⌈m / rows⌉ row blocks (sequential: ⌈m / (rows · S)⌉). A
    // workgroup of W (the width) is L lanes (consecutive words of a row of k: 32 lanes read 128 contiguous bytes) × S = W /
    // L slices; the sums in the packed products' one order (GemvBody, VulkanKernels.Order.cs): each slice takes an
    // aligned run of leaves of the split's rows, and each word an invocation reads feeds rows × (columns per word)
    // multiply-adds kept in registers. The results are stored to y[r, j] when the product has one split in all (`splits`;
    // int8 scaled), else to part[s, r, j] for gemv_reduce. Push: m, n, k, chunk (rows per split, a power of two of
    // leaves), first (the window's first split), splits, leaf (rows per leaf: 32, or the whole k with sequential),
    // sequential (the prompt-sized products' order: one split, slices on rows of x).
    private static SpirvKernel PackedGemv(string name, PackedFormat format, int rows, int lanes)
    {
        var k = new KernelBuilder(name, Block);
        var x = k.Buffer("x");
        var q = k.Buffer(format == PackedFormat.BFloat16 ? "packed" : "q");
        var scales = format == PackedFormat.BFloat16 ? null : k.Buffer("scales");
        var y = k.Buffer("y");
        var (m, n, depth, chunk) = (k.PushInt("m"), k.PushInt("n"), k.PushInt("k"), k.PushInt("chunk"));
        var (firstSplit, splits) = (k.PushInt("first"), k.PushInt("splits"));
        var (leaf, sequential) = (k.PushInt("leaf"), k.PushInt("sequential"));
        var split = firstSplit + k.GroupY;
        var single = splits.Eq(1);
        var body = new GemvBody(k, format, rows, lanes, m, depth, chunk, k.GroupZ, unroll: true, i => x[i], firstSplit, leaf, sequential.Ne(0));
        body.Product(q, scales, n, (_, row, j, total) =>
            y[(split * m + row) * n + j] = format == PackedFormat.Int8 ? k.Select(single, k.MulRounded(total, scales![j]), total) : total);
        return k.Build();
    }

    // y[i] = Σ_s part[s · count + i] for s < splits in their pairwise tree (int8: times scales[i % n]).
    private static SpirvKernel GemvReduce(string name, bool scaled)
    {
        var k = new KernelBuilder(name, Block);
        var part = k.Buffer("part");
        var scales = scaled ? k.Buffer("scales") : null;
        var y = k.Buffer("y");
        var (count, n, splits) = (k.PushInt("count"), k.PushInt("n"), k.PushInt("splits"));
        var stack = new PairwiseStack(k, 1, SplitStackEntries, SumsMerge(k));
        Grid(k, count, i =>
        {
            var total = Pairwise(k, stack, splits, s => part[s * count + i]);
            y[i] = scales is null ? total : k.MulRounded(total, scales[i % n]);
        });
        return k.Build();
    }

    // Signed byte j of the row of words starting at word rowStart.
    private static Val Int8At(KernelBuilder k, Buf q, Val rowStart, Val j)
    {
        var word = q.Int(rowStart + (j >> 2));
        return word.ShiftLeft(24 - 8 * (j & 3)).ShiftRight(k.Int(24)).ToFloat();
    }

    // Signed nibble j of the row of words starting at word rowStart.
    private static Val Int4At(KernelBuilder k, Buf q, Val rowStart, Val j)
    {
        var word = q.Int(rowStart + (j >> 3));
        return word.ShiftLeft(28 - 4 * (j & 7)).ShiftRight(k.Int(28)).ToFloat();
    }

    // The bfloat16 value in word wordIndex: its high half for odd j, its low half for even j.
    private static Val BFloat16At(KernelBuilder k, Buf packed, Val wordIndex, Val j)
    {
        var word = packed.UInt(wordIndex);
        return k.Select((j & 1).Eq(1), word & k.UInt(0xFFFF0000u), word << 16).AsFloat();
    }

    // The IEEE half of column j (low half of the word for even j) as float32, exactly: normal halves by moving the
    // exponent and mantissa, subnormals as mantissa · 2^-24 (a normal float32: nothing depends on the device keeping
    // denormals), infinities and NaNs kept. Integer work only, then one bitcast.
    private static Val Float16At(KernelBuilder k, Buf packed, Val wordIndex, Val j)
    {
        var word = packed.UInt(wordIndex);
        return Float16Of(k, k.Select((j & 1).Eq(1), word >> 16, word & k.UInt(0xFFFFu)));
    }

    // The IEEE half with the bits h (in the low half) as float32: see Float16At.
    private static Val Float16Of(KernelBuilder k, Val h)
    {
        var e = (h >> 10) & k.UInt(0x1Fu);
        var m = h & k.UInt(0x3FFu);
        var sign = (h & k.UInt(0x8000u)) << 16;
        var normal = sign | ((e + k.UInt(112u)) << 23) | (m << 13);
        var special = sign | k.UInt(0x7F800000u) | (m << 13);
        var subnormal = sign | (m.ToFloat() * (1f / 16777216f)).AsUInt();
        return k.Select(e.Eq(k.UInt(0u)), subnormal, k.Select(e.Eq(k.UInt(31u)), special, normal)).AsFloat();
    }

    // The bfloat16 bits of v (as uint in the low half): to nearest, ties to even, in integer arithmetic; a NaN, told by its
    // bits (no float comparison a driver might drop), as the CPU's conversions and caches keep it (BFloat16Bits.Round: its
    // sign and top payload bits, made quiet, (bits >> 16) | 0x40) or, packNaN, as the CPU's PackBFloat16 writes it (0x7FC0).
    private static Val RoundBFloat16(KernelBuilder k, Val v, bool packNaN = false)
    {
        var u = v.AsUInt();
        var rounded = (u + k.UInt(0x7FFFu) + ((u >> 16) & 1)) >> 16;
        return k.Select((u & k.UInt(0x7FFFFFFFu)) > k.UInt(0x7F800000u), packNaN ? k.UInt(0x7FC0u) : (u >> 16) | k.UInt(0x40u), rounded);
    }

    // The IEEE half bits of v (as uint in the low half), as the CPU's (Half) gives them, in integer arithmetic only (no
    // device conversion, so no rounding mode or denormal setting of the driver): to nearest, ties to even, subnormal
    // halves kept, from 65520 on an infinity, below 2^-25 a zero (signed); a NaN sign | 0x7E00 | its payload's top ten bits.
    internal static Val RoundFloat16(KernelBuilder k, Val v)
    {
        var u = v.AsUInt();
        var sign = (u >> 16) & k.UInt(0x8000u);
        var a = u & k.UInt(0x7FFFFFFFu);
        var nan = sign | k.UInt(0x7E00u) | ((a >> 13) & k.UInt(0x3FFu));
        var infinity = sign | k.UInt(0x7C00u);
        var normal = sign | ((a - k.UInt(0x38000000u) + k.UInt(0xFFFu) + ((a >> 13) & k.UInt(1u))) >> 13);

        // A subnormal half (2^-25 to 2^-14): the 24-bit significand shifted right by 126 - exponent (14 to 24; the shift
        // held in that range for the other values, whose result another branch gives), rounded to nearest, ties to even.
        var exponent = a >> 23;
        var shift = k.Min(k.Max(k.UInt(126u) - k.Min(exponent, k.UInt(126u)), k.UInt(14u)), k.UInt(24u));
        var significand = (a & k.UInt(0x7FFFFFu)) | k.UInt(0x800000u);
        var kept = significand.ShiftRight(shift);
        var rest = significand - kept.ShiftLeft(shift);
        var halfway = k.UInt(1u).ShiftLeft(shift - k.UInt(1u));
        var up = (rest > halfway) | (rest.Eq(halfway) & (kept & k.UInt(1u)).Eq(k.UInt(1u)));
        var subnormal = sign | (kept + k.Select(up, k.UInt(1u), k.UInt(0u)));
        return k.Select(a > k.UInt(0x7F800000u), nan,
            k.Select(a >= k.UInt(0x477FF000u), infinity,
                k.Select(a >= k.UInt(0x38800000u), normal,
                    k.Select(exponent >= k.UInt(102u), subnormal, sign))));
    }
}
