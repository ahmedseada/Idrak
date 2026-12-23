// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Gpu.Cuda;

namespace Idrak.Gpu.Vulkan;

/// <summary>
/// How the term lanes take a plain float weight (<see cref="VulkanKernels.TermFormOf"/>): the matrices' kind (float16 for
/// float16 codes, else bfloat16: the kind the stored values fit exactly), W's terms (a 16-bit code as it is: 1, the KHR
/// lane's; a float32 code split exactly into bfloat16 terms in registers: 3, the cooperative_matrix2 lane's) and x's (the
/// fewest of the kind that pass the type's gate).
/// </summary>
internal readonly record struct TermLaneForm(PlainFloat Kind, int WTerms, int XTerms)
{
    /// <summary>Whether the matrices are float16 (x then in float16 terms, each row in its power-of-two scale).</summary>
    public bool Half => Kind == PlainFloat.Half;

    /// <summary>The matrices' component kind.</summary>
    public MatrixComponent Component => Half ? MatrixComponent.Half : MatrixComponent.BFloat16;

    /// <summary>How the lane takes x.</summary>
    public XRounding Rounding => new(Half ? XForm.Float16 : XForm.BFloat16, XTerms);
}

/// <summary>
/// A term lane's kernel: its form, the matrix shape, the workgroup width, the values of k staged a step, and whether it
/// computes one expert's rows (<see cref="VulkanKernels.ProductRows"/>).
/// </summary>
internal readonly record struct TermSpec(TermLaneForm Form, VulkanKernels.CoopShape Shape, int Width, int Depth, bool Grouped = false)
{
    /// <summary>"prompt_terms_half_w1x2_m16n16k16_w128_d32" ("_experts" grouped).</summary>
    public string Name => string.Create(CultureInfo.InvariantCulture,
        $"prompt_terms_{Form.Kind.ToString().ToLowerInvariant()}_w{Form.WTerms}x{Form.XTerms}_m{Shape.M}n{Shape.N}k{Shape.K}_w{Width}_d{Depth}{(Grouped ? "_experts" : "")}");
}

// The KHR term lane of the stored product y [m, n] = x [m, k] · Wᵀ of a 16-bit plain float weight (PlainFloat), on the
// device's matrix units (KHR cooperative matrices, subgroup scope): x carried in terms of the matrices' kind, exactly where
// the 1e-6 floor asks for it. A KHR matrix takes its operands only from memory: W is staged as its 16-bit codes two a
// word, as stored, and loaded as B column by column (a column of B is a row of W). A float32 W would have to be split into
// terms first, which a KHR matrix cannot do in registers: its terms would be staged in workgroup memory a step, which this
// lane does not do, so it is not taken here (the cooperative_matrix2 term lane, VulkanKernels.Coop2Terms.cs, makes its
// terms in registers from its words as stored). x is
// staged as its terms of the kind (ProductPrecision.Terms: float16 2, bfloat16 3), each the rest rounded to nearest even;
// float16's each row first brought into float16's range by the power of two that puts its largest magnitude in
// [2^14, 2^15) (exact, undone on the row's outputs: the proof's row form). The products are W by each of x's terms,
// smallest first, into a fresh float32 accumulator a block (the step's 32 values of k), the block added to the output's
// float32 sum. A workgroup computes 64 rows of x by 64 rows of W as four 32 × 32 subgroup blocks (any number of subgroups
// takes them in rounds). Values past m, n and k are zeros, staged so.
internal static partial class VulkanKernels
{
    /// <summary>How the term lanes take plan <paramref name="p"/>, or null where they have none (not a plain float, or no count of x's terms passes the type's gate).</summary>
    internal static TermLaneForm? TermFormOf(DescribedPlan p)
    {
        var kind = PlainFloatOf(p);
        if (kind == PlainFloat.None)
        {
            return null;
        }

        bool half = kind == PlainFloat.Half;
        int wTerms = kind == PlainFloat.Float32 ? (p.Description.Code.Mantissa + 1 + 7) / 8 : 1;
        int xTerms = ProductPrecision.Terms(p.Description, half ? XForm.Float16 : XForm.BFloat16);
        return xTerms == 0 ? null : new TermLaneForm(kind, wTerms, xTerms);
    }

    /// <summary>Workgroup memory of a term kernel (bytes): x's terms, W's terms, the staged sums, the rows' scales.</summary>
    internal static int TermSharedBytes(TermLaneForm form, int depth) =>
        4 * ((form.XTerms + form.WTerms) * CoopBlock * (depth / 2 + CoopPadWords) + CoopBlock * CoopBlock + (form.Half ? CoopBlock : 0));

    /// <summary>The KHR term lane's kernel of <paramref name="spec"/> (a 16-bit weight's: W as stored, one term).</summary>
    internal static SpirvKernel PromptTerms(TermSpec spec)
    {
        var form = spec.Form;
        var (M, N, K) = (spec.Shape.M, spec.Shape.N, spec.Shape.K);
        if (!CoopShapeUsable(spec.Shape) || spec.Depth % K != 0 || spec.Width < 32 || (spec.Width & (spec.Width - 1)) != 0)
        {
            throw new ArgumentOutOfRangeException(nameof(spec), spec, "A usable shape, a depth of whole K, a power-of-two width of at least 32.");
        }

        if (form.WTerms != 1)
        {
            throw new ArgumentOutOfRangeException(nameof(spec), spec, "A KHR matrix takes W only as stored: a float32 W's terms are made in registers by the cooperative_matrix2 lane.");
        }

        int tm = 32 / M, tn = 32 / N, width = spec.Width, depthSize = spec.Depth, halfDepth = depthSize / 2;
        const int Edge = CoopBlock;
        int stride = halfDepth + CoopPadWords, plane = Edge * stride;
        int blockValues = depthSize;
        var products = TermProducts(form);

        var k = new KernelBuilder(spec.Name, width);
        var (x, w, y) = (k.Buffer("x"), k.Buffer("w"), k.Buffer("y"));
        var (m, n, depth) = (k.PushInt("m"), k.PushInt("n"), k.PushInt("k"));
        var rowsOf = ProductRows.Of(k, m, spec.Grouped);
        var xTerms = k.SharedWords("xTerms", form.XTerms * plane);
        var wTerms = k.SharedWords("wTerms", form.WTerms * plane);
        var staged = k.Shared("staged", Edge * Edge);
        var scales = form.Half ? k.Shared("scales", Edge) : null;
        uint aType = k.MatrixType(M, K, MatrixUse.A, form.Component), bType = k.MatrixType(K, N, MatrixUse.B, form.Component);
        uint accumulatorType = k.MatrixType(M, N, MatrixUse.Accumulator, MatrixComponent.Float);
        var sums = new uint[tm * tn];
        var blocks = new uint[tm * tn];
        for (int i = 0; i < sums.Length; i++)
        {
            (sums[i], blocks[i]) = (k.MatrixLocal(accumulatorType), k.MatrixLocal(accumulatorType));
        }

        var tid = k.LocalX;
        var (m0, n0) = (k.GroupY * Edge, k.GroupX * Edge);

        rowsOf.Body(m0, () =>
        {
            if (scales is not null)
            {
                // Each row's largest magnitude over all of k (32 invocations a row, parts in `staged`), then its power of two.
                k.For(tid >> 5, k.Int(Edge), width / 32, r =>
                {
                    var (q, best) = (tid & 31, k.Local(0f));
                    k.If(m0 + r < rowsOf.Count, () => k.For(q, depth, 32, kk => best.V = k.Max(best.V, k.Abs(x[rowsOf.Row(m0 + r) * depth + kk]))));
                    staged[r * 32 + q] = best.V;
                });
                k.Barrier();
                k.For(tid, k.Int(Edge), width, r =>
                {
                    var best = k.Local(0f);
                    for (int q = 0; q < 32; q++)
                    {
                        best.V = k.Max(best.V, staged[r * 32 + q]);
                    }

                    var exponent = k.BitFieldUExtract(best.V.AsInt(), 23, 8);
                    var field = k.Select(exponent.Eq(0) | exponent.Eq(255), k.Int(127), k.Clamp(268 - exponent, k.Int(1), k.Int(254)));
                    scales[r] = (field << 23).AsFloat();
                });
                k.Barrier();
            }

            var rounds = (4 + k.NumSubgroups - 1) / k.NumSubgroups;
            k.For(k.Int(0), rounds, 1, round =>
            {
                var sub = round * k.NumSubgroups + k.SubgroupId;
                var active = sub < 4;
                var at = k.Min(sub, k.Int(3));
                var (subRow, subCol) = ((at >> 1) * 32, (at & 1) * 32);
                foreach (uint sum in sums)
                {
                    k.MatrixZero(sum, accumulatorType);
                }

                k.For(k.Int(0), depth, depthSize, t0 =>
                {
                    // x's step as its terms, values in pairs along k (consecutive invocations along k).
                    k.For(tid, k.Int(Edge * halfDepth), width, l =>
                    {
                        var (r, p) = (l / halfDepth, l % halfDepth);
                        var (row, kg) = (m0 + r, t0 + 2 * p);
                        var (first, second) = (k.Local(0f), k.Local(0f));
                        k.If((row < rowsOf.Count) & (kg < depth), () => first.V = x[rowsOf.Row(row) * depth + kg]);
                        k.If((row < rowsOf.Count) & (kg + 1 < depth), () => second.V = x[rowsOf.Row(row) * depth + kg + 1]);
                        var (f, s) = (first.V, second.V);
                        if (scales is not null)
                        {
                            (f, s) = (f * scales[r], s * scales[r]);
                        }

                        var ft = XTermsOf(k, form, f);
                        var st = XTermsOf(k, form, s);
                        for (int q = 0; q < form.XTerms; q++)
                        {
                            xTerms[q * plane + r * stride + p] = PairWord(k, form.Half, ft[q], st[q]);
                        }
                    });

                    // W's step as stored (its 16-bit codes); a row of W a column of B.
                    k.For(tid, k.Int(Edge * halfDepth), width, l =>
                    {
                        var (c, word) = (l / halfDepth, l % halfDepth);
                        var row = n0 + c;
                        wTerms[c * stride + word] = StoredStepWord(k, w, false, row, n, depth, t0, word);
                    });

                    k.Barrier();
                    k.If(active, () =>
                    {
                        for (int kq = 0; kq < depthSize; kq += K)
                        {
                            var a = new uint[form.XTerms, tm];
                            var b = new uint[form.WTerms, tn];
                            for (int q = 0; q < form.XTerms; q++)
                            {
                                for (int i = 0; i < tm; i++)
                                {
                                    a[q, i] = k.MatrixLoad(aType, xTerms, q * plane + (subRow + i * M) * stride + kq / 2, stride);
                                }
                            }

                            for (int q = 0; q < form.WTerms; q++)
                            {
                                for (int j = 0; j < tn; j++)
                                {
                                    b[q, j] = k.MatrixLoad(bType, wTerms, q * plane + (subCol + j * N) * stride + kq / 2, stride, columnMajor: true);
                                }
                            }

                            bool opens = kq % blockValues == 0, closes = (kq + K) % blockValues == 0;
                            for (int i = 0; i < tm; i++)
                            {
                                for (int j = 0; j < tn; j++)
                                {
                                    uint block = blocks[i * tn + j];
                                    if (opens)
                                    {
                                        k.MatrixZero(block, accumulatorType);
                                    }

                                    foreach (var (wt, xt) in products)
                                    {
                                        k.MatrixMulAdd(block, accumulatorType, a[xt, i], b[wt, j]);
                                    }

                                    if (closes)
                                    {
                                        k.MatrixAdd(sums[i * tn + j], accumulatorType, block);
                                    }
                                }
                            }
                        }
                    });
                    k.Barrier();                                              // the step is read before the next is staged
                });

                k.If(active, () =>
                {
                    for (int i = 0; i < tm; i++)
                    {
                        for (int j = 0; j < tn; j++)
                        {
                            k.MatrixStore(sums[i * tn + j], accumulatorType, staged, (subRow + i * M) * Edge + subCol + j * N, Edge);
                        }
                    }
                });
            });
            k.Barrier();

            // The outputs, consecutive invocations along a row (a float16 lane's row scale undone).
            k.For(tid, k.Int(Edge * Edge), width, l =>
            {
                var (r, c) = (l >> 6, l & (Edge - 1));
                var (row, col) = (m0 + r, n0 + c);
                k.If((row < rowsOf.Count) & (col < n), () => y[rowsOf.Row(row) * n + col] = scales is null ? staged[l] : staged[l] / scales[r]);
            });
        });
        return k.Build();
    }

    // The term products a block sums, smallest first: (W term, x term) with i + j below x's terms (those of x's terms' own
    // levels; each dropped one at most about 2^-24 of the largest for bfloat16).
    internal static (int W, int X)[] TermProducts(TermLaneForm form)
    {
        var products = new List<(int W, int X)>();
        for (int level = form.XTerms - 1; level >= 0; level--)
        {
            for (int term = Math.Min(level, form.WTerms - 1); term >= 0; term--)
            {
                products.Add((term, level - term));
            }
        }

        return [.. products];
    }

    // x's terms of the lane's kind: each the rest rounded to nearest even (float16's of a value already in its row's scale).
    private static Val[] XTermsOf(KernelBuilder k, TermLaneForm form, Val value)
    {
        var terms = new Val[form.XTerms];
        var rest = value;
        for (int q = 0; q < terms.Length; q++)
        {
            terms[q] = form.Half ? Float16Nearest(k, rest) : BFloat16Nearest(k, rest);
            rest = rest - terms[q];
        }

        return terms;
    }

    // A word of two terms (the first in the low half): float16's bits (exact: each term a float16 number) or bfloat16's.
    private static Val PairWord(KernelBuilder k, bool half, Val first, Val second) =>
        half ? k.PackHalf2x16(first, second) : (first.AsUInt() >> 16) | (second.AsUInt() & k.UInt(0xFFFF0000u));

    /// <summary>
    /// A float32 rounded to the nearest float16 number, ties to even, as a float32 (exact arithmetic: the value over its
    /// float16 step, a power of two, rounded to an integer and scaled back; the step 2^-24 below float16's normal numbers).
    /// Values past float16's range are not rounded to it (a caller scales into it first).
    /// </summary>
    internal static Val Float16Nearest(KernelBuilder k, Val value)
    {
        var exponent = k.BitFieldUExtract(value.AsInt(), 23, 8);
        var step = k.Max(exponent, k.Int(113)) - 10;                    // the step's biased exponent: 2^(e - 10), at least 2^-24
        return k.RoundEven(value * ((254 - step) << 23).AsFloat()) * (step << 23).AsFloat();
    }
}
