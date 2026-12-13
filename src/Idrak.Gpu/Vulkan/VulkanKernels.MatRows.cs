// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Gpu.Vulkan;

// The float32 product's few-rows lane (batched_matmul_rows): c = op(a) · op(b) (+ beta · c) for a few rows of op(a) (a
// decoding step's: at most MatRowsMost), each output still its k terms in turn from +0, one fused multiply-add each, the
// tiled kernels' order (VulkanKernels.Order.cs): the same bits as every other float32 product's choice. Few rows give few
// outputs, so a chain an output leaves most of a workgroup with nothing to add: here every invocation of the workgroup
// stages op(b) for the chains instead. A workgroup of `width` invocations takes `columns` outputs of each row of op(a);
// per stage of D = MatRowsDepth values of k every invocation loads two or four 16-byte words (loads, the measured choice's) of op(b)'s D × columns block
// (b [k, n]: consecutive invocations along n, a row of the block in columns / 4 of them; transposed b [n, k]: along k, a
// column of the block in D / 4 of them) and its share of op(a)'s rows × D values into registers; the chains (invocation
// t: column t % columns of row t / columns) run over the stage before; then the registers are stored as the next stage
// (workgroup memory holds two in turn), one barrier a stage: a stage's loads are in flight while the chains run over the
// one before. Values past k are zeros, past n and m not stored (a zero term adds nothing exactly: the tiled kernels' own
// padding). `vector`: b's rows (transposed: its columns) are whole 16-byte words (n, or k, a multiple of 4), else each
// word of the stage is loaded on its own. beta = 0 writes the product without reading c.
//
// Workgroup memory, each stage's half written only between the barrier ending the chains' reads of it (two stages
// before) and the barrier before their next reads: bStages [2 · D · columns] (b [k, n]: stage row kk at kk · columns;
// transposed: column c at c · (D + 1), so the chains' reads along a column fall in different banks), xStages
// [2 · rows · D] (row r at r · D).
internal static partial class VulkanKernels
{
    /// <summary>Columns of the output one workgroup of the few-rows lane takes: its candidates beside the width.</summary>
    internal static ReadOnlySpan<int> MatRowsColumns => [8, 16, 32, 64];

    /// <summary>The most rows of op(a) the few-rows lane takes (a decoding step's).</summary>
    internal const int MatRowsMost = 8;

    /// <summary>The 16-byte words of op(b) an invocation of the few-rows lane loads a stage: its candidates beside the width and columns.</summary>
    internal static ReadOnlySpan<int> MatRowsLoads => [2, 4];

    /// <summary>Values of k one stage of the few-rows lane holds at a width, its columns and its loads an invocation.</summary>
    internal static int MatRowsDepth(int width, int columns, int loads) => 4 * loads * width / columns;

    /// <summary>Rows of op(a) one workgroup of the few-rows lane takes at a width and its columns (a chain an invocation).</summary>
    internal static int MatRowsRows(int width, int columns) => Math.Min(MatRowsMost, width / columns);

    /// <summary>Workgroup memory of the few-rows lane at a width, its columns and loads (bytes).</summary>
    internal static int MatRowsShared(int width, int columns, int loads, bool transB)
    {
        int depth = MatRowsDepth(width, columns, loads);
        return 4 * 2 * ((transB ? columns * (depth + 1) : depth * columns) + MatRowsRows(width, columns) * depth);
    }

    /// <summary>
    /// The few-rows lane's kernel at <paramref name="width"/> invocations, <paramref name="columns"/> (one of
    /// <see cref="MatRowsColumns"/>) and <paramref name="loads"/> 16-byte words an invocation a stage (one of
    /// <see cref="MatRowsLoads"/>), b transposed or not, its loads of 16 bytes (<paramref name="vector"/>) or of a word.
    /// Bindings a, b, c; push constants batch, m, n, k, transA, transB, beta (batched_matmul's).
    /// </summary>
    internal static SpirvKernel MatMulRows(int width, int columns, int loads, bool transB, bool vector)
    {
        if (width is < MinWidth or > MaxWidth || (width & (width - 1)) != 0 || columns is < 8 or > 64 || (columns & (columns - 1)) != 0 || loads is not (2 or 4))
        {
            throw new ArgumentOutOfRangeException(nameof(columns), columns, "A power-of-two width from MinWidth to MaxWidth, columns 8 to 64, and 2 or 4 loads.");
        }

        int depth = MatRowsDepth(width, columns, loads), rowsMost = MatRowsRows(width, columns);
        int slots = loads;                                                 // 16-byte words of op(b) an invocation stages
        int bStage = transB ? columns * (depth + 1) : depth * columns, xStage = rowsMost * depth;
        int xSlots = (xStage + width - 1) / width;
        int quadsPerRow = transB ? depth / 4 : columns / 4;
        var k = new KernelBuilder(string.Create(CultureInfo.InvariantCulture, $"batched_matmul_rows_c{columns}_l{loads}{(transB ? "_t" : "")}{(vector ? "" : "_any")}"), width);
        var (a, b, c) = (k.Buffer("a"), k.Buffer("b"), k.Buffer("c"));
        var (batch, m, n, depthK) = (k.PushInt("batch"), k.PushInt("m"), k.PushInt("n"), k.PushInt("k"));
        var transA = k.PushInt("transA");
        _ = k.PushInt("transB");                                           // the kernel is made for one layout of b
        var beta = k.PushFloat("beta");
        var ta = transA.Ne(0);
        var bStages = k.Shared("bStages", 2 * bStage);
        var xStages = k.Shared("xStages", 2 * xStage);
        var tid = k.LocalX;
        var colBase = k.GroupX * columns;
        var (column, row) = (tid % columns, tid / columns);
        var chain = row < m;

        // The registers a stage passes through: four words of op(b) a 16-byte word, a value of op(a) a slot.
        var bWords = new Var[slots * 4];
        for (int i = 0; i < bWords.Length; i++)
        {
            bWords[i] = k.Local(0f);
        }

        var xValues = new Var[xSlots];
        for (int i = 0; i < xValues.Length; i++)
        {
            xValues[i] = k.Local(0f);
        }

        k.For(k.GroupZ, batch, bi =>
        {
            var aBase = bi * m * depthK;
            var bBase = bi * depthK * n;
            var acc = k.Local(0f);

            // The stage of k from t0 into the registers (zeros past k, n and the rows).
            void Load(Val t0)
            {
                for (int p = 0; p < slots; p++)
                {
                    int pp = p;
                    var l = tid + p * width;
                    var (outer, quad) = (l / quadsPerRow, l % quadsPerRow);
                    // b [k, n]: stage row `outer` (k = t0 + outer), columns 4 · quad on; transposed: column `outer`, k = t0 + 4 · quad on.
                    var (kk, col) = transB ? (t0 + quad * 4, colBase + outer) : (t0 + outer, colBase + quad * 4);
                    var at = bBase + (transB ? col * depthK + kk : kk * n + col);
                    for (int i = 0; i < 4; i++)
                    {
                        bWords[p * 4 + i].V = k.Float(0f);
                    }

                    if (vector)
                    {
                        k.If((kk < depthK) & (col < n), () =>
                        {
                            var (x0, x1, x2, x3) = b.UInt4(at >> 2);
                            bWords[pp * 4].V = x0.AsFloat();
                            bWords[pp * 4 + 1].V = x1.AsFloat();
                            bWords[pp * 4 + 2].V = x2.AsFloat();
                            bWords[pp * 4 + 3].V = x3.AsFloat();
                        });
                        continue;
                    }

                    for (int i = 0; i < 4; i++)
                    {
                        int ii = i;
                        var inRange = transB ? (kk + ii < depthK) & (col < n) : (kk < depthK) & (col + ii < n);
                        k.If(inRange, () => bWords[pp * 4 + ii].V = b[at + ii]);
                    }
                }

                for (int p = 0; p < xSlots; p++)
                {
                    int pp = p;
                    var l = tid + p * width;
                    var (r, e) = (l / depth, l % depth);
                    xValues[p].V = k.Float(0f);
                    k.If((l < m * depth) & (t0 + e < depthK), () => xValues[pp].V = a[aBase + k.Select(ta, (t0 + e) * m + r, r * depthK + t0 + e)]);
                }
            }

            // The registers into stage `half` (0 or 1) of workgroup memory.
            void Store(int half)
            {
                for (int p = 0; p < slots; p++)
                {
                    var l = tid + p * width;
                    var (outer, quad) = (l / quadsPerRow, l % quadsPerRow);
                    var first = (transB ? outer * (depth + 1) + quad * 4 : outer * columns + quad * 4) + half * bStage;
                    for (int i = 0; i < 4; i++)
                    {
                        bStages[first + i] = bWords[p * 4 + i].V;
                    }
                }

                for (int p = 0; p < xSlots; p++)
                {
                    int pp = p;
                    var l = tid + p * width;
                    if ((p + 1) * width <= xStage)
                    {
                        xStages[l + half * xStage] = xValues[p].V;
                    }
                    else
                    {
                        k.If(l < xStage, () => xStages[l + half * xStage] = xValues[pp].V);
                    }
                }
            }

            // The chain over stage `half`: each term in turn, one fused multiply-add (zeros past k add nothing).
            void Chain(int half) => k.If(chain, () =>
            {
                var (xFirst, bFirst) = (row * depth + half * xStage, (transB ? column * (depth + 1) : column) + half * bStage);
                var sum = acc.V;
                for (int e = 0; e < depth; e++)
                {
                    sum = k.Fma(xStages[xFirst + e], bStages[bFirst + (transB ? e : e * columns)], sum);
                }

                acc.V = sum;
            });

            Load(k.Int(0));
            Store(0);
            k.Barrier();
            k.For(k.Int(0), depthK, 2 * depth, t0 =>
            {
                // Two stages a turn, so each half of workgroup memory is a constant: a stage loaded while the chains run over
                // the one before, stored after them.
                for (int half = 0; half < 2; half++)
                {
                    int h = half;
                    var stage = t0 + half * depth;
                    var next = stage + depth;
                    k.If(stage < depthK, () =>
                    {
                        k.If(next < depthK, () => Load(next));
                        Chain(h);
                        k.If(next < depthK, () => Store(1 - h));
                        k.Barrier();
                    });
                }
            });

            k.If(chain & (colBase + column < n), () =>
            {
                var o = bi * m * n + row * n + colBase + column;
                k.If(beta.Eq(0), () => c[o] = acc.V, () => c[o] = k.Fma(beta, c[o], acc.V));
            });
        }, k.GroupsZ);
        return k.Build();
    }
}
