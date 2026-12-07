// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Gpu.Vulkan;

/// <summary>
/// A cooperative_matrix2 term lane's kernel (<see cref="VulkanKernels.PromptTerms2"/>): its form (a float32 weight's), the
/// workgroup's invocations (the reported flexible bfloat16 shape's), the values of k staged a step, and whether it computes
/// one expert's rows (<see cref="VulkanKernels.ProductRows"/>).
/// </summary>
internal readonly record struct Coop2TermSpec(TermLaneForm Form, int Threads, int Depth, bool Grouped = false)
{
    /// <summary>"prompt_coop2_terms_float32_w3x3_64x64_t256_d32" ("_experts" grouped).</summary>
    public string Name => string.Create(CultureInfo.InvariantCulture,
        $"prompt_coop2_terms_{Form.Kind.ToString().ToLowerInvariant()}_w{Form.WTerms}x{Form.XTerms}_{VulkanKernels.CoopBlock}x{VulkanKernels.CoopBlock}_t{Threads}_d{Depth}{(Grouped ? "_experts" : "")}");
}

// The bfloat16 term lanes on NV cooperative_matrix2 (workgroup-scope matrices: the whole workgroup holds each one). A stored
// float32 operand (a weight, the float32 product's operands, the float32 cache's keys and values) is staged as its float32
// words, as stored (no wider copy anywhere), loaded a block of 16 values of k at a time as a float32 matrix (an accumulator's
// use), and split there in registers into its three exact bfloat16 terms (BFloat16Terms: v = hi + mid + lo, 8 + 8 + 8 bits
// of 24, bfloat16 holding float32's exponent range) by a per-element function a term; each term converted to an A or B
// operand (exact: each term a bfloat16 number). The kept term products and the float32 block sums are the KHR lanes': the
// six products of the largest levels (a term of one operand by a term of the other, their levels summing below three) or,
// for x in its own terms, those of x's terms' levels (TermProducts), smallest first, into a fresh accumulator a block of 16
// values of k, the block added to the output's float32 sums.
//
// The term lane of the stored product y [m, n] = x [m, k] · Wᵀ of a float32 weight (VulkanBackend.Described.Prompt.cs): a
// workgroup computes 64 rows of x by 64 rows of W. Per step of D values of k (32, or 16 where the workgroup memory is
// short): x staged as its bfloat16 terms (x is not a stored value: its terms may be staged), pairs along k
// ([term][row][D / 2 + 4] words); W's 64 rows staged as their float32 words ([row][D + 4]). Per block of 16 values of the
// step: x's terms loaded as A (64 × 16), W's block loaded column by column as a float32 16 × 64 matrix (a column of it a row
// of W) and made its terms as B in registers; the kept products into a fresh block, added to the sums. At the end the sums
// go through workgroup memory to y, consecutive invocations along a row. Rows past m and n and values past k are zeros,
// staged so: nothing is read past a storage.
internal static partial class VulkanKernels
{
    /// <summary>Values of k a block of the cooperative_matrix2 term lanes sums from zero (each matrix operation's depth).</summary>
    internal const int Coop2TermBlock = 16;

    /// <summary>
    /// The per-element functions of a float32 matrix's first <paramref name="count"/> bfloat16 terms: function q gives its
    /// element's term q (hi, mid, lo of <see cref="BFloat16Terms"/>), its low 16 bits zero (a bfloat16 number).
    /// </summary>
    internal static uint[] TermFunctions(KernelBuilder k, int count)
    {
        var functions = new uint[count];
        for (int q = 0; q < count; q++)
        {
            int term = q;
            functions[q] = k.Function(ScalarKind.Float, [ScalarKind.UInt, ScalarKind.UInt, ScalarKind.Float], p =>
            {
                var (hi, mid, lo) = BFloat16Terms(k, p[2]);
                return term switch
                {
                    0 => hi,
                    1 => mid,
                    _ => (lo.AsUInt() & k.UInt(0xFFFF0000u)).AsFloat(),
                };
            });
        }

        return functions;
    }

    /// <summary>
    /// The bfloat16 operands (of <paramref name="operandType"/>, A or B) of the float32 matrix <paramref name="floats"/> (of
    /// the accumulator type <paramref name="floatType"/>), a term each of <paramref name="functions"/>: made in registers.
    /// </summary>
    internal static uint[] TermOperands(KernelBuilder k, uint[] functions, uint floatType, uint operandType, uint floats)
    {
        var operands = new uint[functions.Length];
        for (int q = 0; q < operands.Length; q++)
        {
            operands[q] = k.MatrixOperandOf(operandType, k.MatrixPerElement(floatType, floats, functions[q]));
        }

        return operands;
    }

    /// <summary>
    /// The cooperative_matrix2 term lane's kernel of <paramref name="spec"/> (a float32 weight's: W as stored, its terms in
    /// registers). Bindings x, w, y (offsets grouped); push constants m, n, k (grouped: the expert).
    /// </summary>
    internal static SpirvKernel PromptTerms2(Coop2TermSpec spec)
    {
        var form = spec.Form;
        if (form.Half || form.WTerms < 2 || spec.Depth % Coop2TermBlock != 0 || spec.Depth <= 0 || spec.Threads <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(spec), spec, "A float32 weight's bfloat16 form, a depth of whole blocks of 16, some invocations.");
        }

        const int Edge = CoopBlock, Block = Coop2TermBlock;
        int threads = spec.Threads, depthSize = spec.Depth, halfDepth = depthSize / 2;
        int xStride = halfDepth + CoopPadWords, xPlane = Edge * xStride, wStride = depthSize + CoopPadWords;
        var products = TermProducts(form);
        var scope = MatrixScope.Workgroup;
        var k = new KernelBuilder(spec.Name, threads);
        var (x, w, y) = (k.Buffer("x"), k.Buffer("w"), k.Buffer("y"));
        var (m, n, depth) = (k.PushInt("m"), k.PushInt("n"), k.PushInt("k"));
        var rowsOf = ProductRows.Of(k, m, spec.Grouped);
        var xTerms = k.SharedWords("xTerms", form.XTerms * xPlane);
        var wWords = k.SharedWords("wWords", Edge * wStride);
        var staged = k.Shared("staged", Edge * Edge);
        uint aType = k.MatrixType(Edge, Block, MatrixUse.A, MatrixComponent.BFloat16, scope);
        uint bType = k.MatrixType(Block, Edge, MatrixUse.B, MatrixComponent.BFloat16, scope);
        uint wType = k.MatrixType(Block, Edge, MatrixUse.Accumulator, MatrixComponent.Float, scope);
        uint sumType = k.MatrixType(Edge, Edge, MatrixUse.Accumulator, MatrixComponent.Float, scope);
        var termOf = TermFunctions(k, Math.Min(form.WTerms, form.XTerms));
        uint zero = k.MatrixFilled(sumType, k.Float(0f));
        uint sums = k.MatrixLocal(sumType);
        var tid = k.LocalX;
        var (m0, n0) = (k.GroupY * Edge, k.GroupX * Edge);

        rowsOf.Body(m0, () =>
        {
            k.MatrixSet(sums, zero);
            k.For(k.Int(0), depth, depthSize, t0 =>
            {
                // x's step as its terms, values in pairs along k (consecutive invocations along k).
                k.For(tid, k.Int(Edge * halfDepth), threads, l =>
                {
                    var (r, p) = (l / halfDepth, l % halfDepth);
                    var (row, kg) = (m0 + r, t0 + 2 * p);
                    var (first, second) = (k.Local(0f), k.Local(0f));
                    k.If((row < rowsOf.Count) & (kg < depth), () => first.V = x[rowsOf.Row(row) * depth + kg]);
                    k.If((row < rowsOf.Count) & (kg + 1 < depth), () => second.V = x[rowsOf.Row(row) * depth + kg + 1]);
                    var ft = XTermsOf(k, form, first.V);
                    var st = XTermsOf(k, form, second.V);
                    for (int q = 0; q < form.XTerms; q++)
                    {
                        xTerms[q * xPlane + r * xStride + p] = PairWord(k, false, ft[q], st[q]);
                    }
                });

                // W's step as stored: each row's float32 words (consecutive invocations along k).
                k.For(tid, k.Int(Edge * depthSize), threads, l =>
                {
                    var (c, word) = (l / depthSize, l % depthSize);
                    wWords[c * wStride + word] = StoredStepWord(k, w, true, n0 + c, n, depth, t0, word);
                });
                k.Barrier();

                for (int kq = 0; kq < depthSize; kq += Block)
                {
                    var a = new uint[form.XTerms];
                    for (int q = 0; q < a.Length; q++)
                    {
                        a[q] = k.MatrixLoad(aType, xTerms, k.Int(q * xPlane + kq / 2), xStride);
                    }

                    // W's block, a row of W a column, as its float32 words; its terms made in registers.
                    var b = TermOperands(k, termOf, wType, bType, k.MatrixLoad(wType, wWords, k.Int(kq), wStride, columnMajor: true));
                    uint block = zero;
                    foreach (var (wt, xt) in products)
                    {
                        block = k.MatrixProduct(sumType, a[xt], b[wt], block);
                    }

                    k.MatrixSet(sums, k.MatrixSum(sumType, k.MatrixValue(sums, sumType), block));
                }

                k.Barrier();                                                  // the step is read before the next is staged
            });

            // The outputs through workgroup memory, consecutive invocations along a row.
            k.MatrixStoreValue(k.MatrixValue(sums, sumType), staged, k.Int(0), Edge);
            k.Barrier();
            k.For(tid, k.Int(Edge * Edge), threads, l =>
            {
                var (row, col) = (m0 + (l >> 6), n0 + (l & (Edge - 1)));
                k.If((row < rowsOf.Count) & (col < n), () => y[rowsOf.Row(row) * n + col] = staged[l]);
            });
        });

        return k.Build();
    }
}
