// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Gpu.Vulkan;

// The float32 product's cooperative_matrix2 lane staged ahead (VulkanBackend.Kernels.cs' MatCoop2Staged): the
// cooperative_matrix2 lane's product (VulkanKernels.Coop.cs: each operand's three exact bfloat16 terms, the six products of
// the largest levels, smallest first, into a fresh block of 16 values of k added to the sums, then beta: the same bits) of
// x [m, k] (a product's rows, not transposed, one batch) by op(b) (b [k, n], or transposed [n, k]), in two passes. First
// x's three terms once a product (prompt_xterms_float32: BFloat16Terms of each value, exactly as the lane's per-element
// functions make them; x is not a stored value: its terms may be written), words of two terms along k, a plane a term
// ([3, m, row words], each row padded with zero terms to XTermsAlign values). Then the product: a workgroup computes a
// tile of rows of x by 64 columns of op(b) (Coop2StagedTiles: the measured choice's candidates), the whole workgroup holding
// each matrix; per step of D values of k (a whole number of blocks) every invocation loads its 16-byte words of the step's x
// terms and of op(b)'s words as stored (b's rows, or transposed b's columns, whole 16-byte words) into registers while the
// matrices run over the step before (x's terms loaded as A operands as they are; op(b)'s block loaded as a float32 matrix
// and made its terms in registers by the per-element functions: a stored float32 operand is never staged wider), then the
// registers are stored as the next step, one barrier a step. Rows past m, columns past n and values past k are zeros.
//
// Workgroup memory, each step's half written only between the barrier ending the matrices' reads of it and the barrier
// before their next reads: stages [2 · (3 · rows · (D / 2 + 4) + D · (64 + 4))] words, x's term planes (a row D / 2 words
// and 4 of padding) then op(b)'s step as a D × 64 block of float32 words (a row 64 words and 4 of padding); after the last
// step the same words hold the sums (rows · 64 floats) on their way to c.
internal static partial class VulkanKernels
{
    /// <summary>
    /// The staged cooperative_matrix2 lane's tiles (rows of x a workgroup, the steps' values of k), its candidates; 64 columns
    /// of op(b) each.
    /// </summary>
    internal static readonly (int Rows, int Depth)[] Coop2StagedTiles = [(64, 16), (64, 32), (32, 16), (32, 32)];

    /// <summary>Columns of op(b) one workgroup of the staged cooperative_matrix2 lane computes.</summary>
    internal const int Coop2StagedColumns = 64;

    /// <summary>Workgroup memory of the staged cooperative_matrix2 lane at a tile (bytes, before what the matrices keep).</summary>
    internal static int Coop2StagedSharedBytes(int rows, int depth) =>
        4 * Math.Max(2 * (3 * rows * (depth / 2 + CoopPadWords) + depth * (Coop2StagedColumns + CoopPadWords)), rows * Coop2StagedColumns);

    /// <summary>
    /// x's three bfloat16 terms for the staged cooperative_matrix2 lane (prompt_xterms_float32): bindings x [m, k] and terms
    /// [3, m, row words] (two terms a word along k, the first in the low half; zero terms past k); push constants m, k, row
    /// words. A workgroup of <paramref name="width"/> a row, the grid over the rows in strides.
    /// </summary>
    internal static SpirvKernel Coop2XTerms(int width)
    {
        if (width is < MinWidth or > MaxWidth || (width & (width - 1)) != 0)
        {
            throw new ArgumentOutOfRangeException(nameof(width), width, "A power of two from MinWidth to MaxWidth.");
        }

        var k = new KernelBuilder("prompt_xterms_float32", width);
        var (x, terms) = (k.Buffer("x"), k.Buffer("terms"));
        var (m, depth, rowWords) = (k.PushInt("m"), k.PushInt("k"), k.PushInt("row_words"));
        k.For(k.GroupX, m, row => k.For(k.LocalX, rowWords, width, word =>
        {
            var kg = 2 * word;
            var (first, second) = (k.Local(0f), k.Local(0f));
            k.If(kg < depth, () => first.V = x[row * depth + kg]);
            k.If(kg + 1 < depth, () => second.V = x[row * depth + kg + 1]);
            var (h0, m0, l0) = BFloat16Terms(k, first.V);
            var (h1, m1, l1) = BFloat16Terms(k, second.V);
            Val[] low = [h0, m0, l0], high = [h1, m1, l1];
            for (int q = 0; q < 3; q++)
            {
                // A term's bfloat16 bits (its float32's high half; the lowest term's low bits cleared, as the lane's function does).
                terms[(q * m + row) * rowWords + word] = (low[q].AsUInt() >> 16) | (high[q].AsUInt() & k.UInt(0xFFFF0000u));
            }
        }), k.GroupsX);
        return k.Build();
    }

    /// <summary>
    /// The staged cooperative_matrix2 lane's product at <paramref name="threads"/> invocations (the reported flexible bfloat16
    /// shape's), a tile of <paramref name="rows"/> of x and steps of <paramref name="depth"/> values (one of
    /// <see cref="Coop2StagedTiles"/>), b transposed or not: bindings x's terms, b, c; push constants m, n, k, the terms' row
    /// words, beta.
    /// </summary>
    internal static SpirvKernel Coop2Staged(int threads, int rows, int depth, bool transB)
    {
        const int Columns = Coop2StagedColumns, Block = Coop2TermBlock;
        if (threads is < 1 or > MaxWidth || rows is not (32 or 64) || depth % Block != 0 || XTermsAlign % depth != 0)
        {
            throw new ArgumentOutOfRangeException(nameof(depth), depth, "Invocations from 1 to MaxWidth, 32 or 64 rows, a step of whole blocks dividing XTermsAlign.");
        }

        int halfStep = depth / 2, xStride = halfStep + CoopPadWords, xPlane = rows * xStride, bStride = Columns + CoopPadWords;
        int xWords = 3 * xPlane, stageWords = xWords + depth * bStride;
        int xQuads = 3 * rows * (halfStep / 4), bQuads = depth * Columns / 4, quads = xQuads + bQuads, slots = (quads + threads - 1) / threads;
        int bQuadsPerOuter = transB ? depth / 4 : Columns / 4;
        var scope = MatrixScope.Workgroup;
        var k = new KernelBuilder(string.Create(CultureInfo.InvariantCulture, $"coop2_staged_bf16x3_r{rows}c{Columns}_d{depth}_t{threads}{(transB ? "_t" : "")}"), threads);
        var (xTerms, b, c) = (k.Buffer("xterms"), k.Buffer("b"), k.Buffer("c"));
        var (m, n, depthK, rowWords) = (k.PushInt("m"), k.PushInt("n"), k.PushInt("k"), k.PushInt("row_words"));
        var beta = k.PushFloat("beta");
        var stages = k.SharedWords("stages", Math.Max(2 * stageWords, rows * Columns));
        uint aType = k.MatrixType(rows, Block, MatrixUse.A, MatrixComponent.BFloat16, scope);
        uint bType = k.MatrixType(Block, Columns, MatrixUse.B, MatrixComponent.BFloat16, scope);
        uint bFloats = k.MatrixType(Block, Columns, MatrixUse.Accumulator, MatrixComponent.Float, scope);
        uint sumType = k.MatrixType(rows, Columns, MatrixUse.Accumulator, MatrixComponent.Float, scope);
        var termOf = TermFunctions(k, CoopTerms);
        uint zero = k.MatrixFilled(sumType, k.Float(0f));
        uint sums = k.MatrixLocal(sumType);
        var tid = k.LocalX;
        var (m0, n0) = (k.GroupY * rows, k.GroupX * Columns);
        var registers = new Var[slots * 4];
        for (int i = 0; i < registers.Length; i++)
        {
            registers[i] = k.Local(k.UInt(0));
        }

        // Slot p's 16-byte word of a step: of x's terms (plane, row, place) or of op(b) (b [k, n]: the step's row `outer`,
        // place along n; transposed: column `outer`, place along k), and whether the step has it.
        (Val OfX, Val Outer, Val Quad, Val Inside) Slot(int p)
        {
            var l = tid + p * threads;
            var ofX = l < xQuads;
            var lb = l - xQuads;
            var outer = k.Select(ofX, l / (halfStep / 4), lb / bQuadsPerOuter);
            var quad = k.Select(ofX, l % (halfStep / 4), lb % bQuadsPerOuter);
            return (ofX, outer, quad, (p + 1) * threads <= quads ? k.Bool(true) : l < quads);
        }

        // The step of k from t0 into the registers (zeros past m, n and k).
        void Load(Val t0)
        {
            for (int p = 0; p < slots; p++)
            {
                int pp = p;
                var (ofX, outer, quad, inside) = Slot(p);
                for (int i = 0; i < 4; i++)
                {
                    registers[pp * 4 + i].V = k.UInt(0);
                }

                k.If(inside, () => k.If(ofX, () =>
                {
                    // x's terms: outer = plane · rows + row.
                    var (plane, row) = (outer / rows, outer % rows);
                    k.If(m0 + row < m, () => Take(xTerms, ((plane * m + m0 + row) * rowWords + (t0 >> 1) + quad * 4) >> 2));
                }, () =>
                {
                    if (transB)
                    {
                        var (col, kk) = (n0 + outer, t0 + quad * 4);
                        k.If((col < n) & (kk < depthK), () => Take(b, (col * depthK + kk) >> 2));
                    }
                    else
                    {
                        var (kk, col) = (t0 + outer, n0 + quad * 4);
                        k.If((kk < depthK) & (col < n), () => Take(b, (kk * n + col) >> 2));
                    }
                }));

                void Take(Buf source, Val quadIndex)
                {
                    var (w0, w1, w2, w3) = source.UInt4(quadIndex);
                    (registers[pp * 4].V, registers[pp * 4 + 1].V, registers[pp * 4 + 2].V, registers[pp * 4 + 3].V) = (w0, w1, w2, w3);
                }
            }
        }

        // The registers into step `half` (0 or 1) of workgroup memory: x's term planes as loaded, op(b)'s step as a D × 64
        // block (b [k, n] as loaded; transposed b's four values of k of a column down the block's rows).
        void Store(int half)
        {
            for (int p = 0; p < slots; p++)
            {
                int pp = p;
                var (ofX, outer, quad, inside) = Slot(p);
                k.If(inside, () => k.If(ofX, () =>
                {
                    var first = (outer / rows) * xPlane + (outer % rows) * xStride + quad * 4 + half * stageWords;
                    for (int i = 0; i < 4; i++)
                    {
                        stages[first + i] = registers[pp * 4 + i].V;
                    }
                }, () =>
                {
                    for (int i = 0; i < 4; i++)
                    {
                        var at = transB ? (quad * 4 + i) * bStride + outer : outer * bStride + quad * 4 + i;
                        stages[at + (xWords + half * stageWords)] = registers[pp * 4 + i].V;
                    }
                }));
            }
        }

        // The matrices over step `half`: per block of 16 values, x's terms as A, op(b)'s block made its terms in registers,
        // the six products smallest first into a fresh block, added to the sums.
        void Products(int half)
        {
            int stage = half * stageWords;
            for (int kq = 0; kq < depth; kq += Block)
            {
                var aT = new uint[CoopTerms];
                for (int q = 0; q < CoopTerms; q++)
                {
                    aT[q] = k.MatrixLoad(aType, stages, k.Int(stage + q * xPlane + kq / 2), xStride);
                }

                var bT = TermOperands(k, termOf, bFloats, bType, k.MatrixLoad(bFloats, stages, k.Int(stage + xWords + kq * bStride), bStride));
                uint block = zero;
                foreach (var (ia, jb) in CoopProducts)
                {
                    block = k.MatrixProduct(sumType, aT[ia], bT[jb], block);
                }

                k.MatrixSet(sums, k.MatrixSum(sumType, k.MatrixValue(sums, sumType), block));
            }
        }

        k.MatrixSet(sums, zero);
        Load(k.Int(0));
        Store(0);
        k.Barrier();
        k.For(k.Int(0), depthK, 2 * depth, t0 =>
        {
            for (int half = 0; half < 2; half++)
            {
                int h = half;
                var step = t0 + half * depth;
                var next = step + depth;
                k.If(step < depthK, () =>
                {
                    k.If(next < depthK, () => Load(next));
                    Products(h);
                    k.If(next < depthK, () => Store(1 - h));
                    k.Barrier();
                });
            }
        });

        // The sums through workgroup memory to c, consecutive invocations along a row.
        k.MatrixStore(sums, sumType, stages, k.Int(0), Columns);
        k.Barrier();
        k.For(tid, k.Int(rows * Columns), threads, l =>
        {
            var (r, cc) = (l / Columns, l % Columns);
            var (row, col) = (m0 + r, n0 + cc);
            k.If((row < m) & (col < n), () =>
            {
                var value = stages[l].AsFloat();
                var o = row * n + col;
                k.If(beta.Eq(0), () => c[o] = value, () => c[o] = value + beta * c[o]);
            });
        });
        return k.Build();
    }
}
