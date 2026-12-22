// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// The float32 product (batched_matmul) on the device's matrix units through NV cooperative_matrix2 (workgroup-scope
// matrices of bfloat16 operands and float32 sums, VulkanKernels.Coop2Terms.cs), built where the device reports a
// workgroup-scope bfloat16 shape the kernel tiles (VulkanBackend.Matrix.cs), and run only where the measured tuning finds
// it faster than the float32 kernels.
//
// Precision. Either operand may be a model's float32 weights or the float32 key/value cache (they reach this product as
// values, nothing saying which), so neither is rounded, and neither is held wider than given: each is staged as its float32
// words and split exactly in registers into three bfloat16 terms, v = hi + mid + lo (hi the value rounded to bfloat16 to
// nearest even, mid the rest so rounded, lo the rest after it: 8 + 8 + 8 significant bits of float32's 24, each term exact
// in bfloat16, whose exponent range is float32's, so no value is scaled). Of the nine term products the six of the largest
// levels are kept (a_i · b_j with i + j < 3: those dropped are at most about 2^-24 of |a| · |b| each, float32's own
// rounding), each exact in the float32 sums. Each block of 16 values of k sums its six products, smallest first, into a
// fresh accumulator, added to the output's float32 sum at the block's end (a block sum: one accumulator chained over all of
// k drifts further from float32's sums). A KHR matrix takes its operands only from memory, so its terms would have to be
// staged: no KHR lane computes this product. A value whose terms underflow float32's subnormals (below about 2^-110) loses
// its last bits. An infinite input gives NaN where the float32 kernels give an infinity (its zero terms times infinity).
internal static partial class VulkanKernels
{
    /// <summary>A cooperative-matrix shape a device reports: A is M × K, B is K × N, the accumulator M × N.</summary>
    internal readonly record struct CoopShape(int M, int N, int K)
    {
        /// <summary>"16x16x16" (M × N × K).</summary>
        public override string ToString() => $"{M}x{N}x{K}";
    }

    /// <summary>
    /// The float32 product's cooperative_matrix2 kernel (batched_matmul): the workgroup's invocations (the reported flexible
    /// bfloat16 shape's) and the values of k staged a step (<see cref="CoopDepths"/>, whole blocks of 16).
    /// </summary>
    internal readonly record struct CoopSpec(int Threads, int Depth = 32)
    {
        /// <summary>The kernel's name: "coop2_bf16x3_64x64_t64_d32".</summary>
        public string Name => $"coop2_bf16x3_{CoopBlock}x{CoopBlock}_t{Threads}_d{Depth}";
    }

    /// <summary>Rows (and columns) of the output one cooperative-matrix workgroup computes (the KHR lanes: 2 × 2 subgroup blocks of 32 × 32).</summary>
    public const int CoopBlock = 64;

    /// <summary>
    /// Rows of k a cooperative-matrix lane may stage per step (one or more matrix depths), deepest first: 32 halves the
    /// barriers of 16. The backend takes the deepest whose workgroup memory the device has.
    /// </summary>
    public static readonly int[] CoopDepths = [32, 16];

    // Words of padding at the end of each staged row (16 bytes: rows stay 16-byte aligned, as matrix loads need).
    private const int CoopPadWords = 4;

    // The terms each operand is split into, and the products kept (a term of A by a term of B, smallest first).
    private const int CoopTerms = 3;
    private static readonly (int A, int B)[] CoopProducts = [(2, 0), (1, 1), (0, 2), (1, 0), (0, 1), (0, 0)];

    /// <summary>Whether the kernels can use a reported shape: M, N and K each 8, 16 or 32 (whole tiles of a 32 × 32 subgroup block).</summary>
    public static bool CoopShapeUsable(CoopShape shape) => Usable(shape.M) && Usable(shape.N) && Usable(shape.K);

    private static bool Usable(int size) => size is 8 or 16 or 32;

    /// <summary>
    /// The float32 product's cooperative_matrix2 kernel of <paramref name="spec"/>, generated (the backend keeps the one it
    /// uses). Bindings a, b, c; push constants batch, m, n, k, transA, transB, beta.
    /// </summary>
    public static SpirvKernel Coop(CoopSpec spec)
    {
        if (spec.Threads is < 1 or > MaxWidth || spec.Depth <= 0 || spec.Depth % Coop2TermBlock != 0)
        {
            throw new ArgumentOutOfRangeException(nameof(spec), spec, $"Invocations from 1 to {MaxWidth}, a depth of whole blocks of {Coop2TermBlock}.");
        }

        return CoopGemm(spec);
    }

    // y = op(a) · op(b) (+ beta · y) for one 64 × 64 block of the output per workgroup (grid x = ⌈n / 64⌉, y = ⌈m / 64⌉,
    // batches along z), the whole workgroup holding each matrix. Per step of D along k (32 or 16) the workgroup stages
    // op(a)[64 × D] and op(b)[D × 64] as their float32 words, as given (zeros past m, n or k); per block of 16 values of the
    // step, each operand's block is loaded as a float32 matrix and made its three bfloat16 terms in registers (A: 64 × 16, B:
    // 16 × 64), the six kept products summed into a fresh block, added to the sums. At the end the sums go through workgroup
    // memory to every output in range (plus beta), consecutive invocations along a row.
    //
    // Workgroup memory, each phase separated by a barrier: aWords[64 · (D + 4)] and bWords[D · (64 + 4)] words, written only
    // between the barrier ending a step's products and the barrier before the next step's; staged[64 · 64] the sums, read at
    // the end.
    private static SpirvKernel CoopGemm(CoopSpec spec)
    {
        const int Edge = CoopBlock, EdgeShift = 6, Block = Coop2TermBlock;    // EdgeShift = log2 Edge
        int threads = spec.Threads, depthSize = spec.Depth;
        int strideA = depthSize + CoopPadWords, strideB = Edge + CoopPadWords;   // words a staged row
        var scope = MatrixScope.Workgroup;
        var k = new KernelBuilder(spec.Name, threads);
        var (a, b, c) = (k.Buffer("a"), k.Buffer("b"), k.Buffer("c"));
        var (batch, m, n, depth) = (k.PushInt("batch"), k.PushInt("m"), k.PushInt("n"), k.PushInt("k"));
        var (transA, transB) = (k.PushInt("transA"), k.PushInt("transB"));
        var beta = k.PushFloat("beta");
        var (ta, tb) = (transA.Ne(0), transB.Ne(0));

        var aWords = k.SharedWords("aWords", Edge * strideA);
        var bWords = k.SharedWords("bWords", depthSize * strideB);
        var staged = k.Shared("staged", Edge * Edge);
        uint aType = k.MatrixType(Edge, Block, MatrixUse.A, MatrixComponent.BFloat16, scope);
        uint bType = k.MatrixType(Block, Edge, MatrixUse.B, MatrixComponent.BFloat16, scope);
        uint aFloats = k.MatrixType(Edge, Block, MatrixUse.Accumulator, MatrixComponent.Float, scope);
        uint bFloats = k.MatrixType(Block, Edge, MatrixUse.Accumulator, MatrixComponent.Float, scope);
        uint sumType = k.MatrixType(Edge, Edge, MatrixUse.Accumulator, MatrixComponent.Float, scope);
        var termOf = TermFunctions(k, CoopTerms);
        uint zero = k.MatrixFilled(sumType, k.Float(0f));
        uint sums = k.MatrixLocal(sumType);
        var tid = k.LocalX;
        var rowBase = k.GroupY * Edge;
        var colBase = k.GroupX * Edge;

        k.For(k.GroupZ, batch, bi =>
        {
            var aBase = bi * m * depth;
            var bBase = bi * depth * n;
            k.MatrixSet(sums, zero);
            k.For(k.Int(0), depth, depthSize, t0 =>
            {
                // op(a)[64 × D] as its words: consecutive invocations along k (not transposed) or along m (transposed).
                k.For(tid, k.Int(Edge * depthSize), threads, l =>
                {
                    Val r = l / depthSize, p = l % depthSize;
                    (r, p) = (k.Select(ta, l & (Edge - 1), r), k.Select(ta, l >> EdgeShift, p));
                    var (row, kg) = (rowBase + r, t0 + p);
                    var word = k.Local(k.UInt(0));
                    k.If((row < m) & (kg < depth), () => word.V = a.UInt(aBase + k.Select(ta, kg * m + row, row * depth + kg)));
                    aWords[r * strideA + p] = word.V;
                });

                // op(b)[D × 64] as its words: consecutive invocations along n (not transposed) or along k (transposed).
                k.For(tid, k.Int(depthSize * Edge), threads, l =>
                {
                    Val kk = l >> EdgeShift, p = l & (Edge - 1);
                    (kk, p) = (k.Select(tb, l % depthSize, kk), k.Select(tb, l / depthSize, p));
                    var (col, kg) = (colBase + p, t0 + kk);
                    var word = k.Local(k.UInt(0));
                    k.If((col < n) & (kg < depth), () => word.V = b.UInt(bBase + k.Select(tb, col * depth + kg, kg * n + col)));
                    bWords[kk * strideB + p] = word.V;
                });
                k.Barrier();

                for (int kq = 0; kq < depthSize; kq += Block)
                {
                    var aT = TermOperands(k, termOf, aFloats, aType, k.MatrixLoad(aFloats, aWords, k.Int(kq), strideA));
                    var bT = TermOperands(k, termOf, bFloats, bType, k.MatrixLoad(bFloats, bWords, k.Int(kq * strideB), strideB));
                    uint block = zero;
                    foreach (var (ia, jb) in CoopProducts)
                    {
                        block = k.MatrixProduct(sumType, aT[ia], bT[jb], block);
                    }

                    k.MatrixSet(sums, k.MatrixSum(sumType, k.MatrixValue(sums, sumType), block));
                }

                k.Barrier();                                                  // the step is read before the next is staged
            });

            k.MatrixStoreValue(k.MatrixValue(sums, sumType), staged, k.Int(0), Edge);
            k.Barrier();

            // The outputs, consecutive invocations along a row.
            k.For(tid, k.Int(Edge * Edge), threads, l =>
            {
                var (r, cc) = (l >> EdgeShift, l & (Edge - 1));
                var (row, col) = (rowBase + r, colBase + cc);
                k.If((row < m) & (col < n), () =>
                {
                    var value = staged[l];
                    var o = bi * m * n + row * n + col;
                    k.If(beta.Eq(0), () => c[o] = value, () => c[o] = value + beta * c[o]);
                });
            });
            k.Barrier();                                                  // staged read before the next batch writes it
        }, k.GroupsZ);
        return k.Build();
    }

    /// <summary>
    /// A float32 value's three bfloat16 terms, hi + mid + lo = the value exactly (each as a float32 whose low 16 bits are
    /// zero): hi the value rounded to bfloat16 to nearest even (truncated where rounding would overflow), mid the rest so
    /// rounded, lo the rest after it. An infinity's rests are 0; a NaN is the canonical NaN.
    /// </summary>
    internal static (Val Hi, Val Mid, Val Lo) BFloat16Terms(KernelBuilder k, Val value)
    {
        var rounded = BFloat16Nearest(k, value);
        var hi = k.Select(k.IsInf(rounded) & !k.IsInf(value), (value.AsUInt() & k.UInt(0xFFFF0000u)).AsFloat(), rounded);
        hi = k.Select(value.IsNan(), k.UInt(0x7FC00000u).AsFloat(), hi);
        var rest = k.Select(k.IsInf(hi) | value.IsNan(), k.Float(0f), value - hi);
        var mid = BFloat16Nearest(k, rest);
        return (hi, mid, rest - mid);
    }

    /// <summary>A finite float32 rounded to bfloat16, to nearest even, as a float32 (its low 16 bits zero).</summary>
    internal static Val BFloat16Nearest(KernelBuilder k, Val value)
    {
        var bits = value.AsUInt();
        return ((bits + k.UInt(0x7FFFu) + k.BitFieldUExtract(bits, 16, 1)) & k.UInt(0xFFFF0000u)).AsFloat();
    }
}
