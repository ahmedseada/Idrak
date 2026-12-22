// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Gpu.Vulkan;

// The KHR term lane staged ahead (VulkanBackend.Described.Prompt.cs' PromptTermStagedLane): the term lane's product of a
// 16-bit plain float weight (VulkanKernels.DescribedCoop.cs: x in terms of the matrices' kind, W as stored, the same term
// products into the same block sums of 32 values of k, the same bits), in two passes. First x's terms once a product
// (prompt_xterms: a workgroup a row of x, float16's row first brought into range by its power of two, exactly as the term
// lane does it inside each of its workgroups), written as words of two terms along k, a plane a term ([terms, m, row
// words], each row padded with zero terms to a whole number of XTermsAlign values), with float16's row scales. Then the
// product (prompt_terms_staged): a workgroup computes a tile of rows of x by rows of W (TermsStagedTiles: 64 × 64 as the
// term lane, or half of either side, the measured choice's candidates) as four subgroup blocks of half its rows by half
// its columns; per step of 32 values of k every invocation loads its 16-byte words of the step's x terms and W codes (W's
// rows whole 16-byte words: k a multiple of 8) into registers, the matrices run over the step before (workgroup memory
// holds two in turn), then the registers are stored as the next step: one barrier a step, a step's loads in flight while
// the matrices run over the one before, nothing made in the loop but the products. Rows past m and n are zeros. Every
// output adds the same products into the same blocks as the term lane, whatever the tile: the same bits.
//
// Workgroup memory, each step's half written only between the barrier ending the matrices' reads of it and the barrier
// before their next reads: stages [2 · (terms · rows + columns) · (16 + 4)] words, x's term planes then W's codes, a staged
// row 16 words of the step and 4 of padding (rows stay 16-byte aligned, as matrix loads need); after the last step the
// same words hold each round's sums (rows · columns floats) on their way to y.
internal static partial class VulkanKernels
{
    /// <summary>Values of k a row of x's terms is padded to a whole number of (with zero terms): a whole number of every step of the staged term lane.</summary>
    internal const int XTermsAlign = 64;

    /// <summary>Values of k a block of the staged term lane sums from zero, as the term lane's step (its blocks: the same bits).</summary>
    internal const int TermsStagedBlock = 32;

    /// <summary>Words a row of x's terms takes for rows of <paramref name="k"/> values (two terms a word, padded to XTermsAlign).</summary>
    internal static int XTermRowWords(int k) => (k + XTermsAlign - 1) / XTermsAlign * XTermsAlign / 2;

    /// <summary>
    /// x's terms for the staged term lane (prompt_xterms): bindings x [m, k], terms [form.XTerms, m, row words] (two terms a
    /// word along k, the first in the low half; zero terms past k) and, for float16, scales [m] (each row's power of two);
    /// push constants m, k, row words. A workgroup of <paramref name="width"/> a row, the grid over the rows in strides.
    /// </summary>
    internal static SpirvKernel PromptXTerms(TermLaneForm form, int width)
    {
        if (width is < MinWidth or > MaxWidth || (width & (width - 1)) != 0)
        {
            throw new ArgumentOutOfRangeException(nameof(width), width, "A power of two from MinWidth to MaxWidth.");
        }

        var k = new KernelBuilder(string.Create(CultureInfo.InvariantCulture, $"prompt_xterms_{form.Kind.ToString().ToLowerInvariant()}_x{form.XTerms}"), width);
        var x = k.Buffer("x");
        var terms = k.Buffer("terms");
        var scales = form.Half ? k.Buffer("scales") : null;
        var (m, depth, rowWords) = (k.PushInt("m"), k.PushInt("k"), k.PushInt("row_words"));
        var scratch = form.Half ? k.Shared("scratch", width) : null;
        var tid = k.LocalX;
        k.For(k.GroupX, m, row =>
        {
            Val? scale = null;
            if (scratch is not null)
            {
                // The row's largest magnitude, then the power of two that puts it in [2^14, 2^15) (the term lane's own).
                var best = k.Local(0f);
                k.For(tid, depth, width, kk => best.V = k.Max(best.V, k.Abs(x[row * depth + kk])));
                var most = k.ReduceMax(scratch, best.V);
                var exponent = k.BitFieldUExtract(most.AsInt(), 23, 8);
                var field = k.Select(exponent.Eq(0) | exponent.Eq(255), k.Int(127), k.Clamp(268 - exponent, k.Int(1), k.Int(254)));
                var power = (field << 23).AsFloat();
                k.If(tid.Eq(0), () => scales![row] = power);
                scale = power;
            }

            k.For(tid, rowWords, width, word =>
            {
                var kg = 2 * word;
                var (first, second) = (k.Local(0f), k.Local(0f));
                k.If(kg < depth, () => first.V = x[row * depth + kg]);
                k.If(kg + 1 < depth, () => second.V = x[row * depth + kg + 1]);
                var (f, s) = (first.V, second.V);
                if (scale is { } power)
                {
                    (f, s) = (f * power, s * power);
                }

                var ft = XTermsOf(k, form, f);
                var st = XTermsOf(k, form, s);
                for (int q = 0; q < form.XTerms; q++)
                {
                    terms[(q * m + row) * rowWords + word] = PairWord(k, form.Half, ft[q], st[q]);
                }
            });
        }, k.GroupsX);
        return k.Build();
    }


    /// <summary>
    /// The staged term lane's workgroup tiles (rows of x by rows of W, four subgroup blocks of half the rows by half the rows
    /// of W each) and steps (values of k staged a step, a whole number of blocks), its candidates.
    /// </summary>
    internal static readonly (int Rows, int Columns, int Depth)[] TermsStagedTiles = [(64, 64, 32), (32, 64, 32), (64, 32, 32), (64, 64, 64), (32, 64, 64), (64, 32, 64)];

    /// <summary>Whether a matrix shape tiles a staged term lane's tile (each subgroup block whole matrices).</summary>
    internal static bool TermsStagedShapeTiles(CoopShape shape, int rows, int columns) =>
        CoopShapeUsable(shape) && rows / 2 % shape.M == 0 && columns / 2 % shape.N == 0 && TermsStagedBlock % shape.K == 0;

    /// <summary>Workgroup memory of the staged term lane at a tile and step (bytes): two steps of x's term planes and W's codes, or the sums at the end.</summary>
    internal static int TermsStagedSharedBytes(TermLaneForm form, int rows, int columns, int depth) =>
        4 * Math.Max(2 * (form.XTerms * rows + columns) * (depth / 2 + CoopPadWords), rows * columns);

    /// <summary>
    /// The staged term lane's product of <paramref name="spec"/> (its Depth the values of k a step) at a workgroup tile of
    /// <paramref name="rows"/> of x by <paramref name="columns"/> rows of W (<see cref="TermsStagedTiles"/>; prompt_terms_staged:
    /// a 16-bit weight's, one term, a step of a whole number of blocks of TermsStagedBlock values): bindings x's terms, scales
    /// (float16 only), w, y; push constants m, n, k, the terms' row words.
    /// </summary>
    internal static SpirvKernel PromptTermsStaged(TermSpec spec, int rows, int columns)
    {
        var form = spec.Form;
        var (M, N, K) = (spec.Shape.M, spec.Shape.N, spec.Shape.K);
        if (!TermsStagedShapeTiles(spec.Shape, rows, columns) || spec.Depth is not (32 or 64) || XTermsAlign % spec.Depth != 0 || spec.Width < 32 || (spec.Width & (spec.Width - 1)) != 0
            || form.WTerms != 1 || spec.Grouped)
        {
            throw new ArgumentOutOfRangeException(nameof(spec), spec, "A shape that tiles the workgroup's blocks, a step of 32 or 64 values, a power-of-two width of at least 32, a 16-bit weight, one product's rows.");
        }

        int stepValues = spec.Depth, halfStep = stepValues / 2, quadsPerRow = halfStep / 4;
        int subRows = rows / 2, subColumns = columns / 2;
        int tm = subRows / M, tn = subColumns / N, width = spec.Width;
        int stride = halfStep + CoopPadWords, xPlaneWords = rows * stride, stageWords = (form.XTerms * rows + columns) * stride;
        int xQuads = form.XTerms * rows * quadsPerRow, quads = xQuads + columns * quadsPerRow, slots = (quads + width - 1) / width;
        var products = TermProducts(form);

        var k = new KernelBuilder(string.Create(CultureInfo.InvariantCulture,
            $"prompt_terms_staged_{form.Kind.ToString().ToLowerInvariant()}_x{form.XTerms}_m{M}n{N}k{K}_w{width}_r{rows}c{columns}_d{stepValues}"), width);
        var xTerms = k.Buffer("xterms");
        var scales = form.Half ? k.Buffer("scales") : null;
        var (w, y) = (k.Buffer("w"), k.Buffer("y"));
        var (m, n, depth, rowWords) = (k.PushInt("m"), k.PushInt("n"), k.PushInt("k"), k.PushInt("row_words"));
        var stages = k.SharedWords("stages", Math.Max(2 * stageWords, rows * columns));
        uint aType = k.MatrixType(M, K, MatrixUse.A, form.Component), bType = k.MatrixType(K, N, MatrixUse.B, form.Component);
        uint accumulatorType = k.MatrixType(M, N, MatrixUse.Accumulator, MatrixComponent.Float);
        var sums = new uint[tm * tn];
        var blocks = new uint[tm * tn];
        for (int i = 0; i < sums.Length; i++)
        {
            (sums[i], blocks[i]) = (k.MatrixLocal(accumulatorType), k.MatrixLocal(accumulatorType));
        }

        var tid = k.LocalX;
        var (m0, n0) = (k.GroupY * rows, k.GroupX * columns);
        var wordsPerRow = depth >> 1;                                       // W's row in words (k a multiple of 8: whole 16-byte words)
        var registers = new Var[slots * 4];
        for (int i = 0; i < registers.Length; i++)
        {
            registers[i] = k.Local(k.UInt(0));
        }

        // Slot p's 16-byte word of a step: its plane (x's terms, then W), its staged row and its place in the row, and
        // whether the step has it.
        (Val Plane, Val Row, Val Quad, Val Inside) Slot(int p)
        {
            var l = tid + p * width;
            var ofX = l < xQuads;
            var within = k.Select(ofX, l % (rows * quadsPerRow), l - xQuads);
            return (k.Select(ofX, l / (rows * quadsPerRow), k.Int(form.XTerms)), within / quadsPerRow, within % quadsPerRow,
                (p + 1) * width <= quads ? k.Bool(true) : l < quads);
        }

        // The step of k from t0 into the registers (zeros past m, n and k).
        void Load(Val t0)
        {
            for (int p = 0; p < slots; p++)
            {
                int pp = p;
                var (plane, row, quad, inside) = Slot(p);
                var word = (t0 >> 1) + quad * 4;
                for (int i = 0; i < 4; i++)
                {
                    registers[pp * 4 + i].V = k.UInt(0);
                }

                k.If(inside, () => k.If(plane < form.XTerms,
                    () => k.If(m0 + row < m, () => Take(xTerms, ((plane * m + m0 + row) * rowWords + word) >> 2)),
                    () => k.If((n0 + row < n) & (word < wordsPerRow), () => Take(w, ((n0 + row) * wordsPerRow + word) >> 2))));

                void Take(Buf source, Val quadIndex)
                {
                    var (a, b, c, d) = source.UInt4(quadIndex);
                    (registers[pp * 4].V, registers[pp * 4 + 1].V, registers[pp * 4 + 2].V, registers[pp * 4 + 3].V) = (a, b, c, d);
                }
            }
        }

        // The registers into step half `half` (0 or 1) of workgroup memory (W's plane after x's term planes).
        void Store(Val half)
        {
            for (int p = 0; p < slots; p++)
            {
                int pp = p;
                var (plane, row, quad, inside) = Slot(p);
                var first = half * stageWords + plane * xPlaneWords + row * stride + quad * 4;
                k.If(inside, () =>
                {
                    for (int i = 0; i < 4; i++)
                    {
                        stages[first + i] = registers[pp * 4 + i].V;
                    }
                });
            }
        }

        var rounds = (4 + k.NumSubgroups - 1) / k.NumSubgroups;
        k.For(k.Int(0), rounds, 1, round =>
        {
            var sub = round * k.NumSubgroups + k.SubgroupId;
            var active = sub < 4;
            var at = k.Min(sub, k.Int(3));
            var (subRow, subCol) = ((at >> 1) * subRows, (at & 1) * subColumns);
            foreach (uint sum in sums)
            {
                k.MatrixZero(sum, accumulatorType);
            }

            Load(k.Int(0));
            Store(k.Int(0));
            k.Barrier();
            k.For(k.Int(0), depth, stepValues, t0 =>
            {
                var half = (t0 / stepValues) & 1;
                var more = t0 + stepValues < depth;
                k.If(more, () => Load(t0 + stepValues));
                k.If(active, () =>
                {
                    var stage = half * stageWords;
                    for (int kq = 0; kq < stepValues; kq += K)
                    {
                        var a = new uint[form.XTerms, tm];
                        var b = new uint[tn];
                        for (int q = 0; q < form.XTerms; q++)
                        {
                            for (int i = 0; i < tm; i++)
                            {
                                a[q, i] = k.MatrixLoad(aType, stages, stage + q * xPlaneWords + (subRow + i * M) * stride + kq / 2, stride);
                            }
                        }

                        for (int j = 0; j < tn; j++)
                        {
                            b[j] = k.MatrixLoad(bType, stages, stage + form.XTerms * xPlaneWords + (subCol + j * N) * stride + kq / 2, stride, columnMajor: true);
                        }

                        // A block of TermsStagedBlock values: opened at its first product, added to the sums at its last.
                        bool opens = kq % TermsStagedBlock == 0, closes = (kq + K) % TermsStagedBlock == 0;
                        for (int i = 0; i < tm; i++)
                        {
                            for (int j = 0; j < tn; j++)
                            {
                                uint block = blocks[i * tn + j];
                                if (opens)
                                {
                                    k.MatrixZero(block, accumulatorType);
                                }

                                foreach (var (_, xt) in products)
                                {
                                    k.MatrixMulAdd(block, accumulatorType, a[xt, i], b[j]);
                                }

                                if (closes)
                                {
                                    k.MatrixAdd(sums[i * tn + j], accumulatorType, block);
                                }
                            }
                        }
                    }
                });
                k.If(more, () => Store(1 - half));
                k.Barrier();
            });

            // This round's sums through workgroup memory to y (a float16 lane's row scale undone), consecutive invocations
            // along a row.
            k.If(active, () =>
            {
                for (int i = 0; i < tm; i++)
                {
                    for (int j = 0; j < tn; j++)
                    {
                        k.MatrixStore(sums[i * tn + j], accumulatorType, stages, (subRow + i * M) * columns + subCol + j * N, columns);
                    }
                }
            });
            k.Barrier();
            k.For(tid, k.Int(rows * columns), width, l =>
            {
                var (r, c) = (l / columns, l % columns);
                var owner = (r / subRows) * 2 + c / subColumns;
                var (row, col) = (m0 + r, n0 + c);
                var mine = (owner >= round * k.NumSubgroups) & (owner < (round + 1) * k.NumSubgroups);
                k.If(mine & (row < m) & (col < n), () =>
                {
                    var value = stages[l].AsFloat();
                    y[row * n + col] = scales is null ? value : value / scales[row];
                });
            });
            k.Barrier();                                                  // the sums read before the next round stages again
        });
        return k.Build();
    }
}