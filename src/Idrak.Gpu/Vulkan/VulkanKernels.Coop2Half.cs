// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Gpu.Vulkan;

/// <summary>A cooperative_matrix2 float16 lane's kernel (<see cref="VulkanKernels.Coop2HalfTile"/>): the workgroup's invocations (the reported flexible float16 shape's).</summary>
internal readonly record struct Coop2HalfSpec(int Threads);

// The cooperative_matrix2 float16 lane of the prompt products (VulkanBackend.Described.Prompt.cs), on the device's matrix
// units at workgroup scope (NV cooperative_matrix2: the workgroup holds each matrix, float16 operands and float32 sums), for a
// type with a float16 reading (VulkanReader.Half: its codes exact int8s, every factor one number a pattern block, x more than
// one int8 digit by its gate): y [m, n] = x [m, k] · Wᵀ, x as the float16 terms its gate asks for, each row in its power of
// two (prompt_xterms_half, written once a call; the proof's float16 row form). A workgroup computes 64 rows of x by 64 rows
// of W, k a pattern block a step: W's 64 blocks staged as stored (no wider copy of a weight, its codes, scales or minimums,
// anywhere), then per step of Depth values x's terms (A) and B made in registers by a per-element function: element (r, c)
// the int8 of value r of the step in W row c as a float16 (exact), its field read where the description places it
// (DescribedBlock.Int8InRun: one word a value where the step's fields are affine within words, else placed at run time).
// Where the description has minimums, the same A by a B of ones into a second block sum (each row's sum of x over the
// block). Both block sums from zero over the pattern block (float32 sums, the matrices' order), then one per-element function
// a block: P · (the scales' product · 2^-Shift) ∓ M · (the minimums' product), W's factors read from the column's staged
// block and made float32 in registers, added to the float32 sums. At the end each row's power of two is undone on its way to
// y. Rows past m and n are zeros, staged so: nothing is read past a storage.
internal static partial class VulkanKernels
{
    /// <summary>The cooperative_matrix2 float16 lane's kernel name.</summary>
    internal static string Coop2HalfTileName(VulkanReader reader, Coop2HalfSpec spec) => string.Create(CultureInfo.InvariantCulture,
        $"prompt_coop2_h_{reader.Description.KeyNumber:x8}_{Coop2Edge}x{Coop2Edge}_t{spec.Threads}_x{reader.Half?.XTerms ?? 0}_d{reader.Half?.Depth ?? 0}");

    /// <summary>
    /// The cooperative_matrix2 float16 lane of a reader with a float16 reading (<see cref="VulkanReader.Half"/>). Bindings x's
    /// terms ([terms, m, row words], two float16s a word along k), their scales ([m], each row's power of two), w, y; push
    /// constants m, n, k, the row's bytes, the terms' row words, then the pattern blocks a split of k takes (KSplit: the
    /// grid's z, y a plane a split).
    /// </summary>
    internal static SpirvKernel Coop2HalfTile(VulkanReader reader, Coop2HalfSpec spec)
    {
        var half = reader.Half ?? throw new ArgumentException("No float16 reading of the description.", nameof(reader));
        bool mins = reader.MinStep > 0;
        int step = half.Depth, steps = reader.PatternValues / step, terms = half.XTerms, threads = spec.Threads, pattern = reader.PatternValues;
        int patternBytes = reader.PatternBytes, blockWords = (patternBytes + 3) / 4, wStride = blockWords + 1;
        int stepWords = step / 2, xStride = stepWords + CoopPadWords;
        const int Edge = Coop2Edge;
        var scope = MatrixScope.Workgroup;
        var k = new KernelBuilder(Coop2HalfTileName(reader, spec), threads);
        var (xTerms, xScales) = (k.Buffer("terms"), k.Buffer("scales"));
        var (w, y) = (k.Buffer("w"), k.Buffer("y"));
        var (m, n, depth) = (k.PushInt("m"), k.PushInt("n"), k.PushInt("k"));
        var rowBytes = k.PushUInt("row_bytes");
        var rowWords = k.PushInt("row_words");
        var rowsOf = ProductRows.Of(k, m, false);
        var split = KSplit.Of(k, depth / pattern, false);
        var xs = k.SharedWords("xs", terms * Edge * xStride);
        var ws = k.SharedWords("ws", Edge * wStride);
        var staged = k.Shared("staged", Edge * Edge);
        var tables = reader.Tables(k, k.LocalX, threads);
        var places = reader.PlaceTables(k, k.LocalX, threads);
        uint aType = k.MatrixType(Edge, step, MatrixUse.A, MatrixComponent.Half, scope), bType = k.MatrixType(step, Edge, MatrixUse.B, MatrixComponent.Half, scope);
        uint floatType = k.MatrixType(Edge, Edge, MatrixUse.Accumulator, MatrixComponent.Float, scope);
        float unshift = MathF.ScaleB(1f, -reader.Narrow!.Shift);

        // The per-element functions: B of each step (a code's int8, its field read where the description places it), and
        // the block's factors applied to the block sums.
        var decode = new uint[steps];
        for (int s = 0; s < steps; s++)
        {
            int at = s * step;
            decode[s] = k.Function(ScalarKind.Half, [ScalarKind.UInt, ScalarKind.UInt, ScalarKind.Half], p =>
            {
                var block = new DescribedBlock(reader, new DescribedWords(k, i => ws[i], (p[1] * wStride).AsInt()), tables, places);
                return k.Convert(block.Int8InRun(p[0], at, step)!.Value.Code, ScalarKind.Half);
            });
        }

        ScalarKind[] applied = mins ? [ScalarKind.UInt, ScalarKind.UInt, ScalarKind.Float, ScalarKind.Float] : [ScalarKind.UInt, ScalarKind.UInt, ScalarKind.Float];
        uint apply = k.Function(ScalarKind.Float, applied, p =>
        {
            var block = new DescribedBlock(reader, new DescribedWords(k, i => ws[i], (p[1] * wStride).AsInt()), tables);
            var term = k.MulRounded(p[2], k.MulRounded(block.ScaleProduct(0)!.Value, k.Float(unshift)));
            if (mins)
            {
                var shifted = k.MulRounded(p[3], block.MinProduct(0)!.Value);
                term = reader.Description.MinsAdded ? k.AddRounded(term, shifted) : k.AddRounded(term, -shifted);
            }

            return term;
        });

        uint zero = k.MatrixFilled(floatType, k.Float(0f)), zeroB = k.MatrixFilled(bType, k.Constant(ScalarKind.Half, 0.0));
        uint ones = mins ? k.MatrixFilled(bType, k.Constant(ScalarKind.Half, 1.0)) : 0;
        uint sums = k.MatrixLocal(floatType), blockSums = k.MatrixLocal(floatType), minSums = mins ? k.MatrixLocal(floatType) : 0;
        k.MatrixSet(sums, zero);
        var tid = k.LocalX;
        var (m0, n0) = (k.GroupY * Edge, k.GroupX * Edge);

        rowsOf.Body(m0, () =>
        {
            k.For(split.First, split.Last, 1, block =>
            {
                // W's 64 pattern blocks as stored.
                k.For(tid, k.Int(Edge * blockWords), threads, l =>
                {
                    var (c, j) = (l / blockWords, l % blockWords);
                    var row = n0 + c;
                    var word = k.Local(k.UInt(0));
                    k.If(row < n, () =>
                    {
                        var start = row.ToUInt() * rowBytes + block.ToUInt() * k.UInt((uint)patternBytes);
                        var (first, last) = (start >> 2, (start + k.UInt((uint)(patternBytes - 1))) >> 2);
                        var shift = (start & k.UInt(3u)) << 3;
                        var low = w.UInt(first + j.ToUInt()).ShiftRight(shift);
                        var high = (w.UInt(k.Min(first + j.ToUInt() + k.UInt(1), last)) << 1).ShiftLeft(k.UInt(31) - shift);
                        word.V = low | high;
                    });
                    ws[c * wStride + j] = word.V;
                });
                k.MatrixSet(blockSums, zero);
                if (mins)
                {
                    k.MatrixSet(minSums, zero);
                }

                for (int s = 0; s < steps; s++)
                {
                    if (s > 0)
                    {
                        k.Barrier();                                          // the step before is read before this one is staged
                    }

                    // x's terms of the step (A: [term][row][Depth / 2 words]).
                    var at = block * pattern + step * s;
                    k.For(tid, k.Int(terms * Edge * stepWords), threads, l =>
                    {
                        var (q, r, j) = (l / (Edge * stepWords), (l / stepWords) % Edge, l % stepWords);
                        var value = k.Local(k.UInt(0));
                        k.If(m0 + r < rowsOf.Count, () => value.V = xTerms.UInt((q * m + rowsOf.Row(m0 + r)) * rowWords + at / 2 + j));
                        xs[(q * Edge + r) * xStride + j] = value.V;
                    });
                    k.Barrier();

                    uint b = k.MatrixPerElement(bType, zeroB, decode[s]);
                    for (int q = terms - 1; q >= 0; q--)                      // the smallest term first
                    {
                        uint a = k.MatrixLoad(aType, xs, k.Int(q * Edge * xStride), xStride);
                        k.MatrixSet(blockSums, k.MatrixProduct(floatType, a, b, k.MatrixValue(blockSums, floatType)));
                        if (mins)
                        {
                            k.MatrixSet(minSums, k.MatrixProduct(floatType, a, ones, k.MatrixValue(minSums, floatType)));
                        }
                    }
                }

                // The block's factors applied once to its sums, added to the sums.
                uint scaled = mins
                    ? k.MatrixPerElement(floatType, k.MatrixValue(blockSums, floatType), apply, k.MatrixValue(minSums, floatType))
                    : k.MatrixPerElement(floatType, k.MatrixValue(blockSums, floatType), apply);
                k.MatrixSet(sums, k.MatrixSum(floatType, k.MatrixValue(sums, floatType), scaled));
                k.Barrier();                                                  // the block is read before the next is staged
            });

            // The outputs through workgroup memory, consecutive invocations along a row, each row's power of two undone.
            k.MatrixStoreValue(k.MatrixValue(sums, floatType), staged, k.Int(0), Edge);
            k.Barrier();
            k.For(tid, k.Int(Edge * Edge), threads, l =>
            {
                var (r, c) = (m0 + (l >> 6), n0 + (l & (Edge - 1)));
                k.If((r < rowsOf.Count) & (c < n), () =>
                {
                    var row = rowsOf.Row(r);
                    y[split.Row(row, m) * n + c] = staged[l] / xScales[row];
                });
            });
        });

        return k.Build();
    }
}
