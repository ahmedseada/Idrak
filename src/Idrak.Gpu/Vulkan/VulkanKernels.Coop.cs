// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// The float32 product (batched_matmul) on the device's matrix units through cooperative matrices
// (SPV_KHR_cooperative_matrix) of bfloat16 operands and float32 sums, in the tile shape the device reports
// (VulkanBackend.Matrix.cs). Built only for devices that report such a shape, and run only where the measured tuning finds
// it faster than the float32 kernels.
//
// Precision. Either operand may be a model's float32 weights (they reach this product as values), so neither is rounded:
// each value is split exactly into three bfloat16 terms, v = hi + mid + lo (hi the value rounded to bfloat16 to nearest
// even, mid the rest so rounded, lo the rest after it: 8 + 8 + 8 significant bits of float32's 24, each term exact in
// bfloat16, whose exponent range is float32's, so no value is scaled). Of the nine term products the six of the largest
// levels are kept (a_i · b_j with i + j < 3: those dropped are at most about 2^-24 of |a| · |b| each, float32's own
// rounding), each exact in the float32 sums. Each step of K values of k sums its six products, smallest first, into a fresh
// accumulator, added to the output's float32 sum at the step's end (a block sum: one accumulator chained over all of k
// drifts further from float32's sums). A value whose terms underflow float32's subnormals (below about 2^-110) loses its
// last bits. An infinite input gives NaN where the float32 kernels give an infinity (its zero terms times infinity).
internal static partial class VulkanKernels
{
    /// <summary>A cooperative-matrix shape a device reports: A is M × K, B is K × N, the accumulator M × N.</summary>
    internal readonly record struct CoopShape(int M, int N, int K)
    {
        /// <summary>"16x16x16" (M × N × K).</summary>
        public override string ToString() => $"{M}x{N}x{K}";
    }

    /// <summary>
    /// A cooperative-matrix product kernel of batched_matmul: the matrix shape, the workgroup width, for tests the subgroup
    /// size of an emulation (0: the device's cooperative matrices) and the rows of k staged per step
    /// (<see cref="CoopDepths"/>, at least K).
    /// </summary>
    internal readonly record struct CoopSpec(CoopShape Shape, int Width, int Emulated = 0, int Depth = 32)
    {
        /// <summary>The kernel's name: "coop_bf16x3_m16n16k16_w128_d32" (with "_emulated8" for an emulation).</summary>
        public string Name => $"coop_bf16x3_m{Shape.M}n{Shape.N}k{Shape.K}_w{Width}_d{Depth}{(Emulated > 0 ? $"_emulated{Emulated}" : "")}";
    }

    /// <summary>Rows (and columns) of the output one cooperative-matrix workgroup computes: 2 × 2 subgroup blocks of 32 × 32.</summary>
    public const int CoopBlock = 64;

    /// <summary>
    /// Rows of k a cooperative-matrix product may stage per step (one or more matrix depths), deepest first: 32 halves the
    /// barriers of 16 and takes about 45 KiB of workgroup memory, 16 about 32 KiB. The backend takes the deepest whose
    /// workgroup memory the device has.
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
    /// The cooperative-matrix product kernel of <paramref name="spec"/>, generated (the backend keeps the one it uses). The
    /// width is a power of two from 16 to <see cref="MaxWidth"/> (the kernel's subgroups take the four subgroup blocks of the
    /// workgroup in turns, whatever their number), and an emulation's subgroup size divides the matrix sizes.
    /// </summary>
    public static SpirvKernel Coop(CoopSpec spec)
    {
        if (!CoopShapeUsable(spec.Shape))
        {
            throw new ArgumentOutOfRangeException(nameof(spec), spec.Shape, "Cooperative-matrix sizes are 8, 16 or 32.");
        }

        if (spec.Width is < 16 or > MaxWidth || (spec.Width & (spec.Width - 1)) != 0)
        {
            throw new ArgumentOutOfRangeException(nameof(spec), spec.Width, $"A power of two from 16 to {MaxWidth}.");
        }

        if (Array.IndexOf(CoopDepths, spec.Depth) < 0 || spec.Depth < spec.Shape.K)
        {
            throw new ArgumentOutOfRangeException(nameof(spec), spec.Depth, "A depth of CoopDepths, at least K.");
        }

        if (spec.Emulated < 0 || spec.Emulated > 0 && (spec.Shape.M * spec.Shape.N % spec.Emulated != 0 || spec.Width % spec.Emulated != 0))
        {
            throw new ArgumentOutOfRangeException(nameof(spec), spec.Emulated, "An emulation's subgroup size divides M · N and the width.");
        }

        return CoopGemm(spec);
    }

    // y = op(a) · op(b) (+ beta · y) for one 64 × 64 block of the output per workgroup
    // (grid x = ⌈n / 64⌉, y = ⌈m / 64⌉, batches along z), as four 32 × 32 subgroup blocks of TM × TN matrix
    // tiles (TM = 32 / M, TN = 32 / N). Per batch, in rounds: subgroup g takes subgroup block r · (subgroups) + g, so any
    // number of subgroups computes the four (one round when there are four or more, the others idle in the products but help
    // stage); per step of D along k (32 or 16) the workgroup stages op(a)[64 × D] and op(b)[D × 64] split into their three
    // bfloat16 terms (zeros past m, n or k), each term's values packed two a word as bfloat16 bits; each subgroup, per matrix
    // depth K of the step, adds the six kept term products into a fresh accumulator and that into its tiles' sums; at the
    // end of a round it stores its tiles (float32 sums) into the block's staging; then every output in range is written
    // (plus beta) by consecutive invocations along a row.
    //
    // Workgroup memory, each phase separated by a barrier: aTerms[3 · 64 · (D / 2 + 4)] and bTerms[3 · D · (32 + 4)] words
    // (a term's plane after the other), written only between the barrier ending a step's products and the barrier before the
    // next step's; staged[64 · 64] the rounds' tiles (each subgroup block written by one subgroup), read at the end.
    private static SpirvKernel CoopGemm(CoopSpec spec)
    {
        var (M, N, K) = (spec.Shape.M, spec.Shape.N, spec.Shape.K);
        int tm = 32 / M, tn = 32 / N, width = spec.Width;
        const int Edge = CoopBlock, EdgeShift = 6;                       // EdgeShift = log2 Edge
        int depthSize = spec.Depth, halfDepth = depthSize / 2;
        int strideA = halfDepth + CoopPadWords, strideB = Edge / 2 + CoopPadWords;   // words a staged row
        int planeA = Edge * strideA, planeB = depthSize * strideB;
        var k = new KernelBuilder(spec.Name, width);
        var (a, b, c) = (k.Buffer("a"), k.Buffer("b"), k.Buffer("c"));
        var (batch, m, n, depth) = (k.PushInt("batch"), k.PushInt("m"), k.PushInt("n"), k.PushInt("k"));
        var (transA, transB) = (k.PushInt("transA"), k.PushInt("transB"));
        var beta = k.PushFloat("beta");
        var (ta, tb) = (transA.Ne(0), transB.Ne(0));

        var aTerms = k.SharedWords("aTerms", CoopTerms * planeA);
        var bTerms = k.SharedWords("bTerms", CoopTerms * planeB);
        var staged = k.Shared("staged", Edge * Edge);
        var ops = new MatrixOps(k, spec.Shape, spec.Emulated);
        var sums = new MatrixOps.Accumulator[tm * tn];
        var blocks = new MatrixOps.Accumulator[tm * tn];
        for (int i = 0; i < sums.Length; i++)
        {
            (sums[i], blocks[i]) = (ops.NewAccumulator(), ops.NewAccumulator());
        }

        var tid = k.LocalX;
        var rowBase = k.GroupY * Edge;
        var colBase = k.GroupX * Edge;

        // op(a)[row, kk] and op(b)[kk, col] (in range).
        Val LoadA(Val aBase, Val row, Val kk) => a[aBase + k.Select(ta, kk * m + row, row * depth + kk)];
        Val LoadB(Val bBase, Val kk, Val col) => b[bBase + k.Select(tb, col * depth + kk, kk * n + col)];

        // The words of a pair of values' three terms (the first value's term in the low half): each term's bfloat16 bits.
        void StorePair(SharedWords target, int plane, Val at, Val first, Val second)
        {
            var (f0, f1, f2) = BFloat16Terms(k, first);
            var (s0, s1, s2) = BFloat16Terms(k, second);
            target[at] = (f0.AsUInt() >> 16) | (s0.AsUInt() & k.UInt(0xFFFF0000u));
            target[at + plane] = (f1.AsUInt() >> 16) | (s1.AsUInt() & k.UInt(0xFFFF0000u));
            target[at + 2 * plane] = (f2.AsUInt() >> 16) | (s2.AsUInt() & k.UInt(0xFFFF0000u));
        }

        k.For(k.GroupZ, batch, bi =>
        {
            var aBase = bi * m * depth;
            var bBase = bi * depth * n;
            var rounds = (4 + k.NumSubgroups - 1) / k.NumSubgroups;
            k.For(k.Int(0), rounds, 1, round =>
            {
                var sub = round * k.NumSubgroups + k.SubgroupId;
                var active = sub < 4;
                var at = k.Min(sub, k.Int(3));
                var (subRow, subCol) = ((at >> 1) * 32, (at & 1) * 32);
                foreach (var sum in sums)
                {
                    ops.Zero(sum);
                }

                k.For(k.Int(0), depth, depthSize, t0 =>
                {
                    // op(a)[64 × D] in pairs along k: consecutive invocations along k (not transposed) or along m (transposed).
                    k.For(tid, k.Int(Edge * halfDepth), width, l =>
                    {
                        Val r = l / halfDepth, p = l % halfDepth;
                        (r, p) = (k.Select(ta, l & (Edge - 1), r), k.Select(ta, l >> EdgeShift, p));
                        var (row, kg) = (rowBase + r, t0 + 2 * p);
                        var (first, second) = (k.Local(0f), k.Local(0f));
                        k.If((row < m) & (kg < depth), () => first.V = LoadA(aBase, row, kg));
                        k.If((row < m) & (kg + 1 < depth), () => second.V = LoadA(aBase, row, kg + 1));
                        StorePair(aTerms, planeA, r * strideA + p, first.V, second.V);
                    });

                    // op(b)[D × 64] in pairs along n: consecutive invocations along n (not transposed) or along k (transposed).
                    k.For(tid, k.Int(depthSize * (Edge / 2)), width, l =>
                    {
                        Val kk = l / (Edge / 2), p = l % (Edge / 2);
                        (kk, p) = (k.Select(tb, l % depthSize, kk), k.Select(tb, l / depthSize, p));
                        var (col, kg) = (colBase + 2 * p, t0 + kk);
                        var (first, second) = (k.Local(0f), k.Local(0f));
                        k.If((col < n) & (kg < depth), () => first.V = LoadB(bBase, kg, col));
                        k.If((col + 1 < n) & (kg < depth), () => second.V = LoadB(bBase, kg, col + 1));
                        StorePair(bTerms, planeB, kk * strideB + p, first.V, second.V);
                    });

                    k.Barrier();
                    k.If(active, () =>
                    {
                        for (int kq = 0; kq < depthSize; kq += K)
                        {
                            var aT = new MatrixOps.Operand[CoopTerms, tm];
                            var bT = new MatrixOps.Operand[CoopTerms, tn];
                            for (int q = 0; q < CoopTerms; q++)
                            {
                                for (int i = 0; i < tm; i++)
                                {
                                    aT[q, i] = ops.LoadA(aTerms, q * planeA + (subRow + i * M) * strideA + kq / 2, strideA);
                                }

                                for (int j = 0; j < tn; j++)
                                {
                                    bT[q, j] = ops.LoadB(bTerms, q * planeB + kq * strideB + (subCol + j * N) / 2, strideB);
                                }
                            }

                            for (int i = 0; i < tm; i++)
                            {
                                for (int j = 0; j < tn; j++)
                                {
                                    var block = blocks[i * tn + j];
                                    ops.Zero(block);
                                    foreach (var (ia, jb) in CoopProducts)
                                    {
                                        ops.MulAdd(block, aT[ia, i], bT[jb, j]);
                                    }

                                    ops.Add(sums[i * tn + j], block);
                                }
                            }
                        }
                    });
                    k.Barrier();                                          // the step is read before the next is staged
                });

                k.If(active, () =>
                {
                    for (int i = 0; i < tm; i++)
                    {
                        for (int j = 0; j < tn; j++)
                        {
                            ops.Store(sums[i * tn + j], staged, (subRow + i * M) * Edge + subCol + j * N, Edge);
                        }
                    }
                });
            });
            k.Barrier();

            // The outputs, consecutive invocations along a row.
            k.For(tid, k.Int(Edge * Edge), width, l =>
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
        return ((bits + k.UInt(0x7FFFu) + ((bits >> 16) & k.UInt(1u))) & k.UInt(0xFFFF0000u)).AsFloat();
    }

    // The matrix operations of the products: cooperative matrices of bfloat16 operands staged as words, or (tests, on
    // devices without them) the same operations emulated, each invocation of a subgroup of S (the size the kernel was built
    // for) keeping elements lane, lane + S, … (row-major) of every accumulator and reading its operands' bfloat16 bits from
    // workgroup memory. The emulation runs the rest of the kernel (splitting, staging, rounds, partial blocks) exactly as the
    // device's kernel does, so a device without matrix units can check it against the CPU; it needs the subgroup size to
    // be S.
    private sealed class MatrixOps
    {
        private readonly KernelBuilder _k;
        private readonly CoopShape _shape;
        private readonly int _emulated;
        private readonly uint _aType, _bType, _accumulatorType;

        public MatrixOps(KernelBuilder k, CoopShape shape, int emulated)
        {
            (_k, _shape, _emulated) = (k, shape, emulated);
            if (emulated == 0)
            {
                _aType = k.MatrixType(shape.M, shape.K, MatrixUse.A, MatrixComponent.BFloat16);
                _bType = k.MatrixType(shape.K, shape.N, MatrixUse.B, MatrixComponent.BFloat16);
                _accumulatorType = k.MatrixType(shape.M, shape.N, MatrixUse.Accumulator, MatrixComponent.Float);
            }
        }

        /// <summary>An accumulator: a local cooperative matrix, or an emulation's elements of this invocation.</summary>
        public sealed class Accumulator(uint local, Var[]? lanes)
        {
            public uint Local => local;

            public Var[]? Lanes => lanes;
        }

        /// <summary>A loaded operand: the matrix (its id), or where an emulation reads it (words; the stride in words).</summary>
        public readonly record struct Operand(uint Id, SharedWords Source, Val Offset, int Stride);

        public Accumulator NewAccumulator()
        {
            if (_emulated == 0)
            {
                return new Accumulator(_k.MatrixLocal(_accumulatorType), null);
            }

            var lanes = new Var[_shape.M * _shape.N / _emulated];
            for (int e = 0; e < lanes.Length; e++)
            {
                lanes[e] = _k.Local(ScalarKind.Float);
            }

            return new Accumulator(0, lanes);
        }

        public void Zero(Accumulator accumulator)
        {
            if (accumulator.Lanes is { } lanes)
            {
                foreach (var v in lanes)
                {
                    v.V = _k.Float(0f);
                }
            }
            else
            {
                _k.MatrixZero(accumulator.Local, _accumulatorType);
            }
        }

        public Operand LoadA(SharedWords source, Val offset, int stride) =>
            new(_emulated == 0 ? _k.MatrixLoad(_aType, source, offset, stride) : 0, source, offset, stride);

        public Operand LoadB(SharedWords source, Val offset, int stride) =>
            new(_emulated == 0 ? _k.MatrixLoad(_bType, source, offset, stride) : 0, source, offset, stride);

        // accumulator += a · b.
        public void MulAdd(Accumulator accumulator, Operand a, Operand b)
        {
            if (accumulator.Lanes is not { } lanes)
            {
                _k.MatrixMulAdd(accumulator.Local, _accumulatorType, a.Id, b.Id);
                return;
            }

            var (rows, cols) = Elements();
            _k.For(_k.Int(0), _k.Int(_shape.K), 1, kk =>
            {
                for (int e = 0; e < lanes.Length; e++)
                {
                    var left = Element(a, rows[e], kk);
                    var right = ElementB(b, kk, cols[e]);
                    lanes[e].V = _k.Fma(left, right, lanes[e].V);
                }
            });
        }

        // total += part.
        public void Add(Accumulator total, Accumulator part)
        {
            if (total.Lanes is not { } lanes)
            {
                _k.MatrixAdd(total.Local, _accumulatorType, part.Local);
                return;
            }

            for (int e = 0; e < lanes.Length; e++)
            {
                lanes[e].V = _k.AddRounded(lanes[e].V, part.Lanes![e].V);
            }
        }

        // Stores the accumulator row-major at target[offset + row · stride + col].
        public void Store(Accumulator accumulator, SharedArray target, Val offset, int stride)
        {
            if (accumulator.Lanes is not { } lanes)
            {
                _k.MatrixStore(accumulator.Local, _accumulatorType, target, offset, stride);
                return;
            }

            var (rows, cols) = Elements();
            for (int e = 0; e < lanes.Length; e++)
            {
                target[offset + rows[e] * stride + cols[e]] = lanes[e].V;
            }
        }

        // An emulation's element (row, kk) of an A operand and (kk, col) of a B operand: the bfloat16 bits in its word's half.
        private Val Element(Operand a, Val row, Val kk) => Half(a.Source[a.Offset + row * a.Stride + (kk >> 1)], kk);

        private Val ElementB(Operand b, Val kk, Val col) => Half(b.Source[b.Offset + kk * b.Stride + (col >> 1)], col);

        private Val Half(Val word, Val index) =>
            _k.Select((index & 1).Eq(0), word << 16, word & _k.UInt(0xFFFF0000u)).AsFloat();

        // The (row, column) of each element this invocation keeps in an emulation: element e is lane + S · e, row-major.
        private (Val[] Rows, Val[] Cols) Elements()
        {
            int count = _shape.M * _shape.N / _emulated;
            var (rows, cols) = (new Val[count], new Val[count]);
            for (int e = 0; e < count; e++)
            {
                var index = _k.SubgroupLocalId + _emulated * e;
                (rows[e], cols[e]) = (index / _shape.N, index % _shape.N);
            }

            return (rows, cols);
        }
    }
}
