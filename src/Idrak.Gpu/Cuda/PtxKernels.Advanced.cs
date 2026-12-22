// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;

namespace Idrak.Gpu.Cuda;

// PTX for classification, normalization, embeddings, convolution, pooling and N-D shape operations.
internal static partial class PtxKernels
{
    public static readonly string[] AdvancedNames =
    [
        "exp_f32", "exp_bwd_f32", "log_f32", "log_bwd_f32", "gelu_f32", "gelu_bwd_f32", "gelu_erf_f32", "gelu_erf_bwd_f32", "inv_sqrt_f32",
        "softmax_f32", "softmax_bwd_f32", "argmax_f32", "log_softmax_topk_f32", "class_match_f32",
        "norm_stats_f32", "norm_apply_f32", "norm_bwd_f32", "group_scale_shift_f32", "group_reduce_f32",
        "norm_stats_part_f32", "norm_stats_final_f32", "group_reduce_part_f32", "group_reduce_final_f32", "weight_norm_f32", "weight_norm_bwd_f32",
        "gather_f32", "gather_outside_zero_f32", "index_words_f32", "one_hot_f32", "convert_f32_i32", "convert_i32_f32", "scatter_chain_u32", "scatter_walk_f32", "im2col_f32", "col2im_f32", "maxpool_f32", "maxpool_bwd_f32", "maxpool_bwd_gather_f32",
        "permute_f32", "copy2d_f32", "sum_axis_f32", "sum_axis_rows_f32", "broadcast_axis_f32",
    ];

    public const int MaxPermuteRank = 6;

    /// <summary>The lanes of a PTX warp: the ISA's width, which the shuffle reductions are written for (sum_axis_rows_f32 runs one warp a row).</summary>
    public const int WarpLanes = 32;

    /// <summary>
    /// The split group kernels (norm_stats_part_f32, group_reduce_part_f32 and their final passes): threads of a block (fixed,
    /// so the order of every sum follows the sizes alone, on every device), the elements each thread reads of its chunk,
    /// and the chunk. A group of at least two chunks runs split (CudaBackend.Advanced.cs).
    /// </summary>
    public const int GroupThreads = 256, GroupPerThread = 32, GroupChunk = GroupThreads * GroupPerThread;

    // Constants (not static readonly): Source is built during static initialization, before other partial files'
    // static fields are guaranteed to be initialized.
    private const string Log2E = "0f3FB8AA3B";
    private const string Ln2 = "0f3F317218";
    private const string NegInf = "0fFF800000";

    private static void BuildAdvanced(StringBuilder sb)
    {
        ElementWiseMath(sb);
        RowKernels(sb);
        Normalization(sb);
        Embedding(sb);
        Convolution(sb);
        ShapeKernels(sb);
        BuildConvolution(sb);
        BuildResampling(sb);
        BuildCtc(sb);
        BuildRecurrent(sb);
        BuildPointwise(sb);
        BuildRouting(sb);
    }

    // ------------------------------------------------------------------ element-wise math

    private static void ElementWiseMath(StringBuilder sb)
    {
        Elementwise(sb, "exp_f32", ["x", "y"], [],
            $"""
            ld.global.f32 %f1, [%a_x];
            mul.f32 %f2, %f1, {Log2E};
            ex2.approx.ftz.f32 %f3, %f2;
            st.global.f32 [%a_y], %f3;
            """);

        Elementwise(sb, "exp_bwd_f32", ["x", "y", "dy", "dx"], [],
            """
            ld.global.f32 %f1, [%a_y];
            ld.global.f32 %f2, [%a_dy];
            ld.global.f32 %f3, [%a_dx];
            fma.rn.f32 %f3, %f2, %f1, %f3;
            st.global.f32 [%a_dx], %f3;
            """);

        Elementwise(sb, "log_f32", ["x", "y"], [],
            $"""
            ld.global.f32 %f1, [%a_x];
            lg2.approx.ftz.f32 %f2, %f1;
            mul.f32 %f3, %f2, {Ln2};
            st.global.f32 [%a_y], %f3;
            """);

        Elementwise(sb, "log_bwd_f32", ["x", "y", "dy", "dx"], [],
            """
            ld.global.f32 %f1, [%a_x];
            ld.global.f32 %f2, [%a_dy];
            ld.global.f32 %f3, [%a_dx];
            div.rn.f32 %f4, %f2, %f1;
            add.f32 %f3, %f3, %f4;
            st.global.f32 [%a_dx], %f3;
            """);

        // GELU (tanh approximation). %f6 = t = tanh(k (x + c x³)).
        string geluTanh = $"""
            ld.global.f32 %f1, [%a_x];
            mul.f32 %f2, %f1, %f1;
            mul.f32 %f3, %f2, %f1;
            fma.rn.f32 %f4, %f3, {F(0.044715f)}, %f1;
            mul.f32 %f4, %f4, {F(0.7978845608f)};
            mul.f32 %f5, %f4, {F(2.8853900817779268f)};
            ex2.approx.ftz.f32 %f5, %f5;
            add.f32 %f5, %f5, {One};
            rcp.rn.f32 %f5, %f5;
            fma.rn.f32 %f6, %f5, {F(-2f)}, {One};
            """;

        Elementwise(sb, "gelu_f32", ["x", "y"], [],
            geluTanh + $"""

            add.f32 %f7, %f6, {One};
            mul.f32 %f7, %f7, %f1;
            mul.f32 %f7, %f7, {F(0.5f)};
            st.global.f32 [%a_y], %f7;
            """);

        // Exact GELU: 0.5 x (1 + erf(x/√2)), erf within 1.5e-7 (Abramowitz and Stegun 7.1.26: sign(z) (1 - t poly(t) e^(-z²)),
        // t = 1 / (1 + p |z|)). %f1 = x, %f6 = e^(-z²) = e^(-x²/2), %f7 = erf(z).
        string erf = $"""
            ld.global.f32 %f1, [%a_x];
            mul.f32 %f2, %f1, {F(0.70710678f)};
            abs.f32 %f3, %f2;
            fma.rn.f32 %f4, %f3, {F(0.3275911f)}, {One};
            rcp.rn.f32 %f4, %f4;
            fma.rn.f32 %f5, %f4, {F(1.061405429f)}, {F(-1.453152027f)};
            fma.rn.f32 %f5, %f5, %f4, {F(1.421413741f)};
            fma.rn.f32 %f5, %f5, %f4, {F(-0.284496736f)};
            fma.rn.f32 %f5, %f5, %f4, {F(0.254829592f)};
            mul.f32 %f5, %f5, %f4;
            mul.f32 %f6, %f3, %f3;
            mul.f32 %f6, %f6, {F(-1.4426950408889634f)};
            ex2.approx.ftz.f32 %f6, %f6;
            mul.f32 %f7, %f5, %f6;
            sub.f32 %f7, {One}, %f7;
            setp.lt.f32 %p1, %f2, 0f00000000;
            neg.f32 %f8, %f7;
            selp.f32 %f7, %f8, %f7, %p1;
            """;

        Elementwise(sb, "gelu_erf_f32", ["x", "y"], [],
            erf + $"""

            add.f32 %f9, %f7, {One};
            mul.f32 %f9, %f9, %f1;
            mul.f32 %f9, %f9, {F(0.5f)};
            st.global.f32 [%a_y], %f9;
            """);

        // d/dx = 0.5 (1 + erf(z)) + x e^(-x²/2) / √(2π).
        Elementwise(sb, "gelu_erf_bwd_f32", ["x", "y", "dy", "dx"], [],
            erf + $"""

            add.f32 %f9, %f7, {One};
            mul.f32 %f9, %f9, {F(0.5f)};
            mul.f32 %f10, %f6, %f1;
            fma.rn.f32 %f9, %f10, {F(0.3989422804f)}, %f9;
            ld.global.f32 %f11, [%a_dy];
            ld.global.f32 %f12, [%a_dx];
            fma.rn.f32 %f12, %f11, %f9, %f12;
            st.global.f32 [%a_dx], %f12;
            """);

        Elementwise(sb, "gelu_bwd_f32", ["x", "y", "dy", "dx"], [],
            geluTanh + $"""

            add.f32 %f7, %f6, {One};
            mul.f32 %f7, %f7, {F(0.5f)};
            mul.f32 %f8, %f6, %f6;
            sub.f32 %f8, {One}, %f8;
            mul.f32 %f9, %f2, {F(3f * 0.044715f)};
            add.f32 %f9, %f9, {One};
            mul.f32 %f9, %f9, {F(0.7978845608f)};
            mul.f32 %f8, %f8, %f9;
            mul.f32 %f8, %f8, %f1;
            fma.rn.f32 %f7, %f8, {F(0.5f)}, %f7;
            ld.global.f32 %f10, [%a_dy];
            ld.global.f32 %f11, [%a_dx];
            fma.rn.f32 %f11, %f10, %f7, %f11;
            st.global.f32 [%a_dx], %f11;
            """);

        Elementwise(sb, "inv_sqrt_f32", ["x", "y"], [("f32", "eps")],
            """
            ld.global.f32 %f1, [%a_x];
            add.f32 %f2, %f1, %s_eps;
            sqrt.rn.f32 %f3, %f2;
            rcp.rn.f32 %f4, %f3;
            st.global.f32 [%a_y], %f4;
            """);
    }

    // ------------------------------------------------------------------ one block per row

    private static void RowKernels(StringBuilder sb)
    {
        const string BlockRowStart = """
            mul.lo.u32 %r5, %row, %s_cols;
            mul.wide.u32 %rd1, %r5, 4;
            """;

        // Softmax / log-softmax, one block per row: max, then Σ exp(x - max) (exp stored in y for softmax; not for
        // log-softmax, which reads x again and may be writing over it), then normalize.
        // Each thread revisits only the columns it wrote, so the passes need no synchronization between them.
        RowBlock(sb, "softmax_f32", ["x", "y"], [("u32", "cols"), ("u32", "log")],
            BlockRowStart + $"""
            add.u64 %rd2, %b_x, %rd1;
            add.u64 %rd3, %b_y, %rd1;
            sub.u64 %rd6, %rd3, %rd2;
            mov.f32 %f1, {NegInf};
            """ + "\n" + StridedLoop("MAX", "%rd2", "%s_cols", "max.f32 %f1, %f1, %f2;") + "\n"
            + BlockReduce("RMAX", "%f1", "max", NegInf) + "\n" + $"""
            mov.f32 %f3, {Zero};
            setp.ne.u32 %p3, %s_log, 0;
            """ + "\n" + StridedLoop("EXP", "%rd2", "%s_cols", $"""
            sub.f32 %f2, %f2, %f1;
            mul.f32 %f2, %f2, {Log2E};
            ex2.approx.ftz.f32 %f2, %f2;
            add.u64 %rd7, %rd5, %rd6;
            @!%p3 st.global.f32 [%rd7], %f2;
            add.f32 %f3, %f3, %f2;
            """) + "\n" + BlockReduce("RSUM", "%f3", "add", Zero) + "\n" + $"""
            @%p3 bra LOGPATH;
            rcp.rn.f32 %f4, %f3;
            """ + "\n" + StridedLoop("NORM", "%rd3", "%s_cols", """
            mul.f32 %f2, %f2, %f4;
            st.global.f32 [%rd5], %f2;
            """) + "\n" + $"""
            bra FINISHED;
            LOGPATH:
            lg2.approx.ftz.f32 %f5, %f3;
            fma.rn.f32 %f5, %f5, {Ln2}, %f1;
            """ + "\n" + StridedLoop("LOGNORM", "%rd2", "%s_cols", """
            sub.f32 %f2, %f2, %f5;
            add.u64 %rd7, %rd5, %rd6;
            st.global.f32 [%rd7], %f2;
            """) + "\nFINISHED:");

        // Softmax: dx += y (dy - Σ dy·y). Log-softmax: dx += dy - exp(y) Σ dy. One block per row.
        RowBlock(sb, "softmax_bwd_f32", ["y", "dy", "dx"], [("u32", "cols"), ("u32", "log")],
            BlockRowStart + $"""
            add.u64 %rd2, %b_y, %rd1;
            add.u64 %rd3, %b_dy, %rd1;
            add.u64 %rd4, %b_dx, %rd1;
            sub.u64 %rd6, %rd3, %rd2;
            sub.u64 %rd8, %rd4, %rd2;
            setp.ne.u32 %p3, %s_log, 0;
            mov.f32 %f1, {Zero};
            """ + "\n" + StridedLoop("DOT", "%rd2", "%s_cols", """
            add.u64 %rd7, %rd5, %rd6;
            ld.global.f32 %f3, [%rd7];
            mul.f32 %f4, %f3, %f2;
            selp.f32 %f4, %f3, %f4, %p3;
            add.f32 %f1, %f1, %f4;
            """) + "\n" + BlockReduce("RDOT", "%f1", "add", Zero) + "\n" + StridedLoop("GRAD", "%rd2", "%s_cols", $"""
            add.u64 %rd7, %rd5, %rd6;
            ld.global.f32 %f3, [%rd7];
            add.u64 %rd9, %rd5, %rd8;
            ld.global.f32 %f4, [%rd9];
            sub.f32 %f5, %f3, %f1;
            mul.f32 %f5, %f5, %f2;
            mul.f32 %f6, %f2, {Log2E};
            ex2.approx.ftz.f32 %f6, %f6;
            mul.f32 %f6, %f6, %f1;
            sub.f32 %f6, %f3, %f6;
            selp.f32 %f5, %f6, %f5, %p3;
            add.f32 %f4, %f4, %f5;
            st.global.f32 [%rd9], %f4;
            """));

        // Index of the row's first maximum: each thread's first maximum over its columns, then the block's (ties go to the
        // smaller index). One block per row.
        static string RowArgMax(string label, string rowPtr, string value, string index) => $"""
            mov.f32 {value}, {NegInf};
            mov.u32 {index}, 0xFFFFFFFF;
            """ + "\n" + StridedLoop(label, rowPtr, "%s_cols", $"""
            setp.gt.f32 %p8, %f2, {value};
            setp.eq.u32 %p9, {index}, 0xFFFFFFFF;
            or.pred %p8, %p8, %p9;
            selp.f32 {value}, %f2, {value}, %p8;
            selp.b32 {index}, %r6, {index}, %p8;
            """) + "\n" + BlockArgMax("R" + label, value, index);

        RowBlock(sb, "argmax_f32", ["x", "y"], [("u32", "cols")],
            BlockRowStart + """
            add.u64 %rd2, %b_x, %rd1;
            """ + "\n" + RowArgMax("ARG", "%rd2", "%f1", "%r7") + "\n" + """
            setp.eq.u32 %p3, %tx, 0;
            cvt.rn.f32.u32 %f7, %r7;
            @%p3 st.global.f32 [%a_y], %f7;
            """);

        // The best k log-probabilities of a row and their columns (Backend.LogSoftmaxTopK), one block per row: the max (NaN
        // ignored), Σ exp(x - max) (a NaN makes it NaN, so the row has no candidate), shift = max + log Σ; then k passes, each
        // the block's arg-max of v = x - shift over the entries after the previous pick in the order (larger v, then the
        // smaller column), -∞ and NaN never picked; thread 0 writes each pick (-∞ and -1 once none is left). Each pass reads
        // the row coalesced; the sums are block trees of a fixed shape.
        RowBlock(sb, "log_softmax_topk_f32", ["x", "values", "indices"], [("u32", "cols"), ("u32", "k")],
            BlockRowStart + $"""
            add.u64 %rd2, %b_x, %rd1;
            mov.f32 %f1, {NegInf};
            """ + "\n" + StridedLoop("TKMAX", "%rd2", "%s_cols", "max.f32 %f1, %f1, %f2;") + "\n"
            + BlockReduce("RTKMAX", "%f1", "max", NegInf) + "\n" + $"""
            mov.f32 %f3, {Zero};
            """ + "\n" + StridedLoop("TKEXP", "%rd2", "%s_cols", $"""
            sub.f32 %f2, %f2, %f1;
            mul.f32 %f2, %f2, {Log2E};
            ex2.approx.ftz.f32 %f2, %f2;
            add.f32 %f3, %f3, %f2;
            """) + "\n" + BlockReduce("RTKSUM", "%f3", "add", Zero) + "\n" + $"""
            lg2.approx.ftz.f32 %f5, %f3;
            fma.rn.f32 %f5, %f5, {Ln2}, %f1;
            mov.f32 %f6, {PosInf};
            mov.u32 %r10, 0;
            mov.u32 %r12, 0;
            setp.eq.u32 %p5, %tx, 0;
            TKPASS:
            setp.ge.u32 %p6, %r12, %s_k;
            @%p6 bra TKPASS_END;
            mov.f32 %f7, {NegInf};
            mov.u32 %r11, 0xFFFFFFFF;
            """ + "\n" + StridedLoop("TKPICK", "%rd2", "%s_cols", """
            sub.f32 %f8, %f2, %f5;
            setp.lt.f32 %p3, %f8, %f6;
            setp.eq.f32 %p4, %f8, %f6;
            setp.gt.and.u32 %p4, %r6, %r10, %p4;
            or.pred %p3, %p3, %p4;
            setp.gt.and.f32 %p3, %f8, %f7, %p3;
            selp.f32 %f7, %f8, %f7, %p3;
            selp.b32 %r11, %r6, %r11, %p3;
            """) + "\n" + BlockArgMax("RTKPICK", "%f7", "%r11") + "\n" + """
            mad.lo.u32 %r13, %row, %s_k, %r12;
            mul.wide.u32 %rd8, %r13, 4;
            add.u64 %rd9, %b_values, %rd8;
            add.u64 %rd10, %b_indices, %rd8;
            @%p5 st.global.f32 [%rd9], %f7;
            @%p5 st.global.s32 [%rd10], %r11;
            mov.f32 %f6, %f7;
            mov.u32 %r10, %r11;
            add.u32 %r12, %r12, 1;
            bra TKPASS;
            TKPASS_END:
            """);

        RowBlock(sb, "class_match_f32", ["p", "t", "y"], [("u32", "cols"), ("f32", "threshold")],
            BlockRowStart + $"""
            setp.eq.u32 %p3, %tx, 0;
            setp.ne.u32 %p4, %s_cols, 1;
            @%p4 bra MULTI;
            ld.global.f32 %f8, [%a_p];
            ld.global.f32 %f9, [%a_t];
            setp.ge.f32 %p5, %f8, %s_threshold;
            setp.ge.f32 %p6, %f9, {F(0.5f)};
            xor.pred %p5, %p5, %p6;
            selp.f32 %f10, {Zero}, {One}, %p5;
            bra WRITE;
            MULTI:
            add.u64 %rd2, %b_p, %rd1;
            add.u64 %rd3, %b_t, %rd1;
            """ + "\n" + RowArgMax("ARGP", "%rd2", "%f1", "%r7") + "\n" + RowArgMax("ARGT", "%rd3", "%f3", "%r8") + "\n" + $"""
            setp.eq.u32 %p5, %r7, %r8;
            selp.f32 %f10, {One}, {Zero}, %p5;
            WRITE:
            @%p3 st.global.f32 [%a_y], %f10;
            """);
    }

    // ------------------------------------------------------------------ grouped normalization

    /// <summary>Emits the index of group element %rJ: ((j / inner) * groups + g) * inner + j % inner, into %rIdx.</summary>
    private static string GroupElement(string j, string idx) => $"""
        div.u32 %r10, {j}, %inner;
        rem.u32 %r11, {j}, %inner;
        mad.lo.u32 %r12, %r10, %groups, %g;
        mad.lo.u32 {idx}, %r12, %inner, %r11;
        """;

    /// <summary>
    /// Block-wide sum of <paramref name="value"/> through shared array <paramref name="shared"/> (a tree of fixed shape over
    /// <paramref name="threads"/> threads, BlockSize when 0); afterwards every thread can read [%sbase].
    /// </summary>
    private static string BlockReduce(string shared, string value, string label, int threads = 0)
    {
        var invariant = CultureInfo.InvariantCulture;
        var sb = new StringBuilder();
        sb.AppendLine(invariant, $"mov.u32 %sbase, {shared};");
        sb.AppendLine("add.u32 %saddr, %sbase, %toff;");
        sb.AppendLine(invariant, $"st.shared.f32 [%saddr], {value};");
        sb.AppendLine("bar.sync 0;");
        for (int stride = (threads > 0 ? threads : BlockSize) / 2; stride > 0; stride /= 2)
        {
            sb.AppendLine(invariant, $"setp.ge.u32 %p2, %thr, {stride};");
            sb.AppendLine(invariant, $"@%p2 bra {label}{stride};");
            sb.AppendLine("ld.shared.f32 %f20, [%saddr];");
            sb.AppendLine(invariant, $"ld.shared.f32 %f21, [%saddr+{stride * 4}];");
            sb.AppendLine("add.f32 %f20, %f20, %f21;");
            sb.AppendLine("st.shared.f32 [%saddr], %f20;");
            sb.AppendLine(invariant, $"{label}{stride}:");
            sb.AppendLine("bar.sync 0;");
        }

        return sb.ToString();
    }

    /// <summary>Header of a one-block-per-group kernel: %g, %thr, %toff, %outer/%groups/%inner, %m = outer*inner.</summary>
    private static void GroupKernelStart(StringBuilder sb, string name, string[] pointers, string extraParams)
    {
        sb.AppendLine($".visible .entry {name}(");
        foreach (var p in pointers)
        {
            sb.AppendLine($"    .param .u64 p_{p},");
        }

        sb.AppendLine("    .param .u32 p_outer,");
        sb.AppendLine("    .param .u32 p_groups,");
        sb.Append("    .param .u32 p_inner");
        sb.AppendLine(extraParams);
        sb.AppendLine(")");
        sb.AppendLine(EntryOpen());
        sb.AppendLine($"""
                .reg .pred %p<8>;
                .reg .f32 %f<32>;
                .reg .b32 %r<32>;
                .reg .b64 %rd<16>;
                .reg .u32 %g, %thr, %toff, %outer, %groups, %inner, %m, %j, %sbase, %saddr;
                .reg .u64 {string.Join(", ", pointers.Select(p => "%rd_" + p))};
                .shared .align 4 .f32 s1[{BlockSize}];
                .shared .align 4 .f32 s2[{BlockSize}];
                mov.u32 %g, %ctaid.x;
                mov.u32 %thr, %tid.x;
                shl.b32 %toff, %thr, 2;
                ld.param.u32 %outer, [p_outer];
                ld.param.u32 %groups, [p_groups];
                ld.param.u32 %inner, [p_inner];
                mul.lo.u32 %m, %outer, %inner;
            """);
        foreach (var p in pointers)
        {
            sb.AppendLine($"    ld.param.u64 %rd_{p}, [p_{p}];");
            sb.AppendLine($"    cvta.to.global.u64 %rd_{p}, %rd_{p};");
        }
    }

    // Weight normalization along rows: one block of RowThreads per row, the row's sum of squares through a block
    // reduction of fixed shape (the same order on every device), then the row scaled by gain / ‖row‖.
    private static void WeightNormKernels(StringBuilder sb)
    {
        const string RowStart = """
            mul.lo.u32 %r5, %row, %s_cols;
            mul.wide.u32 %rd1, %r5, 4;
            add.u64 %rd2, %b_direction, %rd1;
            """;

        // weight = gain[r] · direction / ‖direction‖ per row.
        RowBlock(sb, "weight_norm_f32", ["gain", "direction", "weight"], [("u32", "cols")],
            RowStart + $"""
            add.u64 %rd3, %b_weight, %rd1;
            sub.u64 %rd6, %rd3, %rd2;
            mov.f32 %f1, {Zero};
            """ + "\n" + StridedLoop("WN", "%rd2", "%s_cols", "fma.rn.f32 %f1, %f2, %f2, %f1;") + "\n"
            + BlockReduce("WNSUM", "%f1", "add", Zero) + "\n" + """
            sqrt.rn.f32 %f1, %f1;
            ld.global.f32 %f3, [%a_gain];
            div.rn.f32 %f1, %f3, %f1;
            """ + "\n" + StridedLoop("WW", "%rd2", "%s_cols", """
            mul.f32 %f2, %f2, %f1;
            add.u64 %rd7, %rd5, %rd6;
            st.global.f32 [%rd7], %f2;
            """));

        // With n = ‖direction‖ and dot = Σ dweight · direction per row: dgain[r] += dot / n (flags & 1) and
        // ddirection += gain[r] / n · (dweight − direction · dot / n²) (flags & 2).
        RowBlock(sb, "weight_norm_bwd_f32", ["gain", "direction", "dweight", "dgain", "ddirection"], [("u32", "cols"), ("u32", "flags")],
            RowStart + $"""
            add.u64 %rd3, %b_dweight, %rd1;
            sub.u64 %rd6, %rd3, %rd2;
            add.u64 %rd4, %b_ddirection, %rd1;
            sub.u64 %rd8, %rd4, %rd2;
            mov.f32 %f1, {Zero};
            mov.f32 %f11, {Zero};
            """ + "\n" + StridedLoop("WB", "%rd2", "%s_cols", """
            fma.rn.f32 %f1, %f2, %f2, %f1;
            add.u64 %rd7, %rd5, %rd6;
            ld.global.f32 %f3, [%rd7];
            fma.rn.f32 %f11, %f3, %f2, %f11;
            """) + "\n" + BlockReduce("WBS", "%f1", "add", Zero) + "\n" + BlockReduce("WBD", "%f11", "add", Zero) + "\n" + """
            sqrt.rn.f32 %f4, %f1;
            rcp.rn.f32 %f5, %f4;
            ld.global.f32 %f6, [%a_gain];
            mul.f32 %f7, %f6, %f5;
            mul.f32 %f8, %f11, %f5;
            mul.f32 %f9, %f7, %f11;
            div.rn.f32 %f9, %f9, %f1;
            and.b32 %r7, %s_flags, 1;
            setp.ne.u32 %p5, %r7, 0;
            setp.eq.u32 %p6, %tx, 0;
            and.pred %p5, %p5, %p6;
            @%p5 ld.global.f32 %f12, [%a_dgain];
            @%p5 add.f32 %f12, %f12, %f8;
            @%p5 st.global.f32 [%a_dgain], %f12;
            and.b32 %r8, %s_flags, 2;
            setp.eq.u32 %p7, %r8, 0;
            @%p7 bra DONE;
            """ + "\n" + StridedLoop("WV", "%rd2", "%s_cols", """
            add.u64 %rd7, %rd5, %rd6;
            ld.global.f32 %f3, [%rd7];
            mul.f32 %f13, %f3, %f7;
            mul.f32 %f14, %f2, %f9;
            sub.f32 %f13, %f13, %f14;
            add.u64 %rd9, %rd5, %rd8;
            ld.global.f32 %f15, [%rd9];
            add.f32 %f15, %f15, %f13;
            st.global.f32 [%rd9], %f15;
            """));
    }

    private static void Normalization(StringBuilder sb)
    {
        // Mean, variance and 1/sqrt(var + eps) of each group; one block per group, two passes over its elements.
        string[] statsPointers = ["x", "mean", "var", "invstd"];
        GroupKernelStart(sb, "norm_stats_f32", statsPointers, ",\n    .param .f32 p_eps\n");
        sb.AppendLine("""
                mov.f32 %f1, 0f00000000;
                mov.u32 %j, %thr;
            PASS1:
                setp.ge.u32 %p1, %j, %m;
                @%p1 bra PASS1_END;
            """ + GroupElement("%j", "%r13") + $"""
                mul.wide.u32 %rd1, %r13, 4;
                add.u64 %rd1, %rd_x, %rd1;
                ld.global.f32 %f2, [%rd1];
                add.f32 %f1, %f1, %f2;
                add.u32 %j, %j, {BlockSize};
                bra PASS1;
            PASS1_END:
            """ + BlockReduce("s1", "%f1", "R1_") + """
                ld.shared.f32 %f3, [%sbase];
                cvt.rn.f32.u32 %f4, %m;
                div.rn.f32 %f5, %f3, %f4;
                bar.sync 0;
                mov.f32 %f1, 0f00000000;
                mov.u32 %j, %thr;
            PASS2:
                setp.ge.u32 %p1, %j, %m;
                @%p1 bra PASS2_END;
            """ + GroupElement("%j", "%r13") + $"""
                mul.wide.u32 %rd1, %r13, 4;
                add.u64 %rd1, %rd_x, %rd1;
                ld.global.f32 %f2, [%rd1];
                sub.f32 %f2, %f2, %f5;
                fma.rn.f32 %f1, %f2, %f2, %f1;
                add.u32 %j, %j, {BlockSize};
                bra PASS2;
            PASS2_END:
            """ + BlockReduce("s2", "%f1", "R2_") + """
                setp.ne.u32 %p3, %thr, 0;
                @%p3 bra DONE;
                ld.shared.f32 %f6, [%sbase];
                div.rn.f32 %f7, %f6, %f4;
                ld.param.f32 %f8, [p_eps];
                add.f32 %f9, %f7, %f8;
                sqrt.rn.f32 %f9, %f9;
                rcp.rn.f32 %f9, %f9;
                mul.wide.u32 %rd2, %g, 4;
                add.u64 %rd3, %rd_mean, %rd2;
                st.global.f32 [%rd3], %f5;
                add.u64 %rd3, %rd_var, %rd2;
                st.global.f32 [%rd3], %f7;
                add.u64 %rd3, %rd_invstd, %rd2;
                st.global.f32 [%rd3], %f9;
            DONE:
                ret;
            }
            """);

        // sumA[g] += Σ a; sumAB[g] += Σ a·b (when hasB). One block per group: no atomics needed.
        string[] reducePointers = ["a", "b", "suma", "sumab"];
        GroupKernelStart(sb, "group_reduce_f32", reducePointers, ",\n    .param .u32 p_hasb\n");
        sb.AppendLine("""
                ld.param.u32 %r20, [p_hasb];
                setp.ne.u32 %p4, %r20, 0;
                mov.f32 %f1, 0f00000000;
                mov.f32 %f10, 0f00000000;
                mov.u32 %j, %thr;
            LOOP:
                setp.ge.u32 %p1, %j, %m;
                @%p1 bra LOOP_END;
            """ + GroupElement("%j", "%r13") + $"""
                mul.wide.u32 %rd1, %r13, 4;
                add.u64 %rd2, %rd_a, %rd1;
                ld.global.f32 %f2, [%rd2];
                add.f32 %f1, %f1, %f2;
                @!%p4 bra NEXT;
                add.u64 %rd3, %rd_b, %rd1;
                ld.global.f32 %f3, [%rd3];
                fma.rn.f32 %f10, %f2, %f3, %f10;
            NEXT:
                add.u32 %j, %j, {BlockSize};
                bra LOOP;
            LOOP_END:
            """ + BlockReduce("s1", "%f1", "RA_") + """
                ld.shared.f32 %f11, [%sbase];
            """ + BlockReduce("s2", "%f10", "RB_") + """
                ld.shared.f32 %f12, [%sbase];
                setp.ne.u32 %p3, %thr, 0;
                @%p3 bra DONE;
                mul.wide.u32 %rd4, %g, 4;
                add.u64 %rd5, %rd_suma, %rd4;
                ld.global.f32 %f13, [%rd5];
                add.f32 %f13, %f13, %f11;
                st.global.f32 [%rd5], %f13;
                @!%p4 bra DONE;
                add.u64 %rd5, %rd_sumab, %rd4;
                ld.global.f32 %f13, [%rd5];
                add.f32 %f13, %f13, %f12;
                st.global.f32 [%rd5], %f13;
            DONE:
                ret;
            }
            """);

        SplitGroupKernels(sb);
        WeightNormKernels(sb);

        const string Group = """
            div.u32 %r5, %i, %s_inner;
            rem.u32 %r5, %r5, %s_groups;
            mul.wide.u32 %rd1, %r5, 4;
            """;

        Elementwise(sb, "norm_apply_f32", ["x", "mean", "invstd", "y"], [("u32", "groups"), ("u32", "inner")],
            Group + """
            add.u64 %rd2, %b_mean, %rd1;
            add.u64 %rd3, %b_invstd, %rd1;
            ld.global.f32 %f1, [%a_x];
            ld.global.f32 %f2, [%rd2];
            ld.global.f32 %f3, [%rd3];
            sub.f32 %f4, %f1, %f2;
            mul.f32 %f4, %f4, %f3;
            st.global.f32 [%a_y], %f4;
            """);

        Elementwise(sb, "norm_bwd_f32", ["dxhat", "xhat", "s1", "s2", "invstd", "dx"], [("u32", "groups"), ("u32", "inner"), ("f32", "m")],
            Group + """
            add.u64 %rd2, %b_s1, %rd1;
            add.u64 %rd3, %b_s2, %rd1;
            add.u64 %rd4, %b_invstd, %rd1;
            ld.global.f32 %f1, [%a_dxhat];
            ld.global.f32 %f2, [%a_xhat];
            ld.global.f32 %f3, [%a_dx];
            ld.global.f32 %f4, [%rd2];
            ld.global.f32 %f5, [%rd3];
            ld.global.f32 %f6, [%rd4];
            mul.f32 %f7, %f1, %s_m;
            sub.f32 %f7, %f7, %f4;
            mul.f32 %f8, %f2, %f5;
            sub.f32 %f7, %f7, %f8;
            div.rn.f32 %f9, %f6, %s_m;
            fma.rn.f32 %f3, %f9, %f7, %f3;
            st.global.f32 [%a_dx], %f3;
            """);

        // flags: 1 = has scale, 2 = has shift, 4 = accumulate into y.
        GroupScaleShift(sb, null);
    }

    // ------------------------------------------------------------------ split group reductions

    // A group of M = outer · inner elements in chunks of GroupChunk: block g · chunks + c reads chunk c of group g, each of
    // its GroupThreads threads the elements c · GroupChunk + %thr + GroupThreads · k (k < GroupPerThread), every load into
    // a register of its own (rule 80), and writes the chunk's result to `part`; a final block per group combines its chunks'
    // results, each thread its chunks %thr, %thr + GroupThreads, ... in order, then a tree of fixed shape. Every sum's order
    // follows the sizes alone, on every device (rule 86). part: the first results of every block, then the second.
    private static void SplitGroupKernels(StringBuilder sb)
    {
        var invariant = CultureInfo.InvariantCulture;
        (string, string)[] sizes = [("u32", "outer"), ("u32", "groups"), ("u32", "inner"), ("u32", "chunks")];

        // Each chunk's mean and the sum of squares around it, from the values held in registers (two passes, no second
        // read); the final pass merges the chunks' (count, mean, M2) in order (Chan et al.), never E[x²] − E[x]².
        SplitGroupStart(sb, "norm_stats_part_f32", ["x", "part"], sizes, [("f32", "s1"), ("f32", "s2")]);
        sb.Append(ChunkLoads("%rd_x", null));
        sb.AppendLine("    mov.f32 %f1, 0f00000000;");
        for (int k = 0; k < GroupPerThread; k++)
        {
            sb.AppendLine(invariant, $"    add.f32 %f1, %f1, %va{k};");
        }

        sb.Append(BlockReduce("s1", "%f1", "R1_", GroupThreads));
        sb.AppendLine("""
                ld.shared.f32 %f2, [%sbase];
                cvt.rn.f32.u32 %f3, %r6;
                div.rn.f32 %f4, %f2, %f3;
                mov.f32 %f5, 0f00000000;
            """);
        for (int k = 0; k < GroupPerThread; k++)
        {
            sb.AppendLine(invariant, $"""
                    add.u32 %r14, %thr, {GroupThreads * k};
                    setp.lt.u32 %p1, %r14, %r6;
                    sub.f32 %f6, %va{k}, %f4;
                    selp.f32 %f6, %f6, 0f00000000, %p1;
                    fma.rn.f32 %f5, %f6, %f6, %f5;
                """);
        }

        sb.Append(BlockReduce("s2", "%f5", "R2_", GroupThreads));
        sb.AppendLine("""
                ld.shared.f32 %f7, [%sbase];

            """ + PartStore("%f4", "%f7"));

        // The chunks' (count, mean, M2) merged per group; then the mean, the variance and 1/sqrt(variance + eps).
        SplitGroupStart(sb, "norm_stats_final_f32", ["part", "mean", "var", "invstd"], [.. sizes, ("f32", "eps")],
            [("u32", "sn"), ("f32", "smean"), ("f32", "sm2")]);
        sb.AppendLine(invariant, $$"""
                mov.u32 %thr, %tid.x;
                shl.b32 %toff, %thr, 2;
                mul.lo.u32 %r1, %s_outer, %s_inner;
                mov.u32 %r2, %ctaid.x;
                mul.lo.u32 %r3, %r2, %s_chunks;
                mul.lo.u32 %r4, %s_groups, %s_chunks;
                mul.wide.u32 %rd1, %r4, 4;
                mov.u32 %r5, 0;
                mov.f32 %f1, 0f00000000;
                mov.f32 %f2, 0f00000000;
                mov.u32 %r6, %thr;
            CHUNKS:
                setp.ge.u32 %p1, %r6, %s_chunks;
                @%p1 bra CHUNKS_END;
                mul.lo.u32 %r8, %r6, {{GroupChunk}};
                sub.u32 %r7, %r1, %r8;
                min.u32 %r7, %r7, {{GroupChunk}};
                add.u32 %r8, %r3, %r6;
                mul.wide.u32 %rd2, %r8, 4;
                add.u64 %rd3, %rd_part, %rd2;
                ld.global.f32 %f3, [%rd3];
                add.u64 %rd4, %rd3, %rd1;
                ld.global.f32 %f4, [%rd4];
            {{ChanMerge()}}
                add.u32 %r6, %r6, {{GroupThreads}};
                bra CHUNKS;
            CHUNKS_END:
                mov.u32 %r10, sn;
                add.u32 %r10, %r10, %toff;
                mov.u32 %r11, smean;
                add.u32 %r11, %r11, %toff;
                mov.u32 %r12, sm2;
                add.u32 %r12, %r12, %toff;
                st.shared.u32 [%r10], %r5;
                st.shared.f32 [%r11], %f1;
                st.shared.f32 [%r12], %f2;
                bar.sync 0;
            """);
        for (int stride = GroupThreads / 2; stride > 0; stride /= 2)
        {
            sb.AppendLine(invariant, $"""
                    setp.ge.u32 %p2, %thr, {stride};
                    @%p2 bra TREE{stride};
                    ld.shared.u32 %r7, [%r10+{stride * 4}];
                    ld.shared.f32 %f3, [%r11+{stride * 4}];
                    ld.shared.f32 %f4, [%r12+{stride * 4}];
                {ChanMerge()}
                    st.shared.u32 [%r10], %r5;
                    st.shared.f32 [%r11], %f1;
                    st.shared.f32 [%r12], %f2;
                TREE{stride}:
                    bar.sync 0;
                """);
        }

        sb.AppendLine("""
                setp.ne.u32 %p1, %thr, 0;
                @%p1 bra DONE;
                cvt.rn.f32.u32 %f5, %r1;
                div.rn.f32 %f6, %f2, %f5;
                add.f32 %f7, %f6, %s_eps;
                sqrt.rn.f32 %f7, %f7;
                rcp.rn.f32 %f7, %f7;
                mul.wide.u32 %rd5, %r2, 4;
                add.u64 %rd6, %rd_mean, %rd5;
                st.global.f32 [%rd6], %f1;
                add.u64 %rd6, %rd_var, %rd5;
                st.global.f32 [%rd6], %f6;
                add.u64 %rd6, %rd_invstd, %rd5;
                st.global.f32 [%rd6], %f7;
            DONE:
                ret;
            }

            """);

        // Each chunk's Σ a and Σ a·b (when hasb); the final pass adds each group's chunks, in order, to sumA and sumAB.
        SplitGroupStart(sb, "group_reduce_part_f32", ["a", "b", "part"], [.. sizes, ("u32", "hasb")], [("f32", "s1"), ("f32", "s2")]);
        sb.AppendLine("    setp.ne.u32 %p4, %s_hasb, 0;");
        sb.Append(ChunkLoads("%rd_a", "%rd_b"));
        sb.AppendLine("""
                mov.f32 %f1, 0f00000000;
                mov.f32 %f10, 0f00000000;
            """);
        for (int k = 0; k < GroupPerThread; k++)
        {
            sb.AppendLine(invariant, $"    add.f32 %f1, %f1, %va{k};");
            sb.AppendLine(invariant, $"    fma.rn.f32 %f10, %va{k}, %vb{k}, %f10;");
        }

        sb.Append(BlockReduce("s1", "%f1", "RA_", GroupThreads));
        sb.AppendLine("    ld.shared.f32 %f11, [%sbase];");
        sb.Append(BlockReduce("s2", "%f10", "RB_", GroupThreads));
        sb.AppendLine("""
                ld.shared.f32 %f12, [%sbase];

            """ + PartStore("%f11", "%f12"));

        SplitGroupStart(sb, "group_reduce_final_f32", ["part", "suma", "sumab"], [("u32", "groups"), ("u32", "chunks"), ("u32", "hasb")],
            [("f32", "s1"), ("f32", "s2")]);
        sb.AppendLine(invariant, $"""
                mov.u32 %thr, %tid.x;
                shl.b32 %toff, %thr, 2;
                mov.u32 %r1, %ctaid.x;
                mul.lo.u32 %r2, %r1, %s_chunks;
                mul.lo.u32 %r3, %s_groups, %s_chunks;
                mul.wide.u32 %rd1, %r3, 4;
                mov.f32 %f1, 0f00000000;
                mov.f32 %f10, 0f00000000;
                mov.u32 %r4, %thr;
            CHUNKS:
                setp.ge.u32 %p1, %r4, %s_chunks;
                @%p1 bra CHUNKS_END;
                add.u32 %r5, %r2, %r4;
                mul.wide.u32 %rd2, %r5, 4;
                add.u64 %rd3, %rd_part, %rd2;
                ld.global.f32 %f2, [%rd3];
                add.u64 %rd4, %rd3, %rd1;
                ld.global.f32 %f3, [%rd4];
                add.f32 %f1, %f1, %f2;
                add.f32 %f10, %f10, %f3;
                add.u32 %r4, %r4, {GroupThreads};
                bra CHUNKS;
            CHUNKS_END:
            """);
        sb.Append(BlockReduce("s1", "%f1", "RA_", GroupThreads));
        sb.AppendLine("    ld.shared.f32 %f11, [%sbase];");
        sb.Append(BlockReduce("s2", "%f10", "RB_", GroupThreads));
        sb.AppendLine("""
                ld.shared.f32 %f12, [%sbase];
                setp.ne.u32 %p1, %thr, 0;
                @%p1 bra DONE;
                mul.wide.u32 %rd5, %r1, 4;
                add.u64 %rd6, %rd_suma, %rd5;
                ld.global.f32 %f13, [%rd6];
                add.f32 %f13, %f13, %f11;
                st.global.f32 [%rd6], %f13;
                setp.eq.u32 %p3, %s_hasb, 0;
                @%p3 bra DONE;
                add.u64 %rd6, %rd_sumab, %rd5;
                ld.global.f32 %f13, [%rd6];
                add.f32 %f13, %f13, %f12;
                st.global.f32 [%rd6], %f13;
            DONE:
                ret;
            }

            """);
    }

    /// <summary>
    /// Header of a split group kernel: GroupThreads threads (.maxntid, rule 87), the pointers in %rd_name, the scalars in
    /// %s_name, %thr / %toff / %sbase / %saddr for BlockReduce, the value registers %va and %vb, the shared arrays `shared`.
    /// </summary>
    private static void SplitGroupStart(StringBuilder sb, string name, string[] pointers, (string Type, string Name)[] scalars,
        (string Type, string Name)[] shared)
    {
        var invariant = CultureInfo.InvariantCulture;
        sb.AppendLine(invariant, $".visible .entry {name}(");
        sb.AppendLine(string.Join(",\n", pointers.Select(p => $"    .param .u64 p_{p}").Concat(scalars.Select(s => $"    .param .{s.Type} p_{s.Name}"))));
        sb.AppendLine(")");
        sb.AppendLine(invariant, $".maxntid {GroupThreads}, 1, 1");
        sb.AppendLine(EntryOpen());
        sb.AppendLine(invariant, $"""
                .reg .pred %p<8>;
                .reg .f32 %f<32>;
                .reg .f32 %va<{GroupPerThread}>;
                .reg .f32 %vb<{GroupPerThread}>;
                .reg .b32 %r<32>;
                .reg .b64 %rd<16>;
                .reg .u32 %thr, %toff, %sbase, %saddr;
            """);
        foreach (var (type, array) in shared)
        {
            sb.AppendLine(invariant, $"    .shared .align 4 .{type} {array}[{GroupThreads}];");
        }

        foreach (string p in pointers)
        {
            sb.AppendLine(invariant, $"    .reg .u64 %rd_{p};");
            sb.AppendLine(invariant, $"    ld.param.u64 %rd_{p}, [p_{p}];");
            sb.AppendLine(invariant, $"    cvta.to.global.u64 %rd_{p}, %rd_{p};");
        }

        foreach (var (type, scalar) in scalars)
        {
            sb.AppendLine(invariant, $"    .reg .{type} %s_{scalar};");
            sb.AppendLine(invariant, $"    ld.param.{type} %s_{scalar}, [p_{scalar}];");
        }
    }

    /// <summary>
    /// The chunk's elements of this thread (see SplitGroupKernels) from <paramref name="a"/> into %va0 … and, where %p4,
    /// from <paramref name="b"/> into %vb0 … (0 past the group's end): (o, i) = (element / inner, element % inner) stepped
    /// by GroupThreads without a division, the element at ((o · groups + g) · inner + i). Leaves %r2 = the block, %r3 = g,
    /// %r6 = the chunk's elements.
    /// </summary>
    private static string ChunkLoads(string a, string? b)
    {
        var invariant = CultureInfo.InvariantCulture;
        var sb = new StringBuilder();
        sb.AppendLine(invariant, $"""
                mov.u32 %thr, %tid.x;
                shl.b32 %toff, %thr, 2;
                mul.lo.u32 %r1, %s_outer, %s_inner;
                mov.u32 %r2, %ctaid.x;
                div.u32 %r3, %r2, %s_chunks;
                rem.u32 %r4, %r2, %s_chunks;
                mul.lo.u32 %r5, %r4, {GroupChunk};
                sub.u32 %r6, %r1, %r5;
                min.u32 %r6, %r6, {GroupChunk};
                add.u32 %r7, %r5, %thr;
                div.u32 %r8, %r7, %s_inner;
                rem.u32 %r9, %r7, %s_inner;
                mov.u32 %r10, {GroupThreads};
                div.u32 %r11, %r10, %s_inner;
                rem.u32 %r12, %r10, %s_inner;
            """);
        for (int k = 0; k < GroupPerThread; k++)
        {
            sb.AppendLine(invariant, $"""
                    mad.lo.u32 %r13, %r8, %s_groups, %r3;
                    mad.lo.u32 %r13, %r13, %s_inner, %r9;
                    mul.wide.u32 %rd1, %r13, 4;
                    add.u64 %rd2, {a}, %rd1;
                    add.u32 %r14, %thr, {GroupThreads * k};
                    setp.lt.u32 %p1, %r14, %r6;
                    mov.f32 %va{k}, 0f00000000;
                    @%p1 ld.global.f32 %va{k}, [%rd2];
                """);
            if (b is not null)
            {
                sb.AppendLine(invariant, $"""
                        add.u64 %rd3, {b}, %rd1;
                        and.pred %p5, %p1, %p4;
                        mov.f32 %vb{k}, 0f00000000;
                        @%p5 ld.global.f32 %vb{k}, [%rd3];
                    """);
            }

            if (k + 1 < GroupPerThread)
            {
                sb.AppendLine("""
                        add.u32 %r9, %r9, %r12;
                        add.u32 %r8, %r8, %r11;
                        setp.ge.u32 %p3, %r9, %s_inner;
                        selp.u32 %r15, %s_inner, 0, %p3;
                        sub.u32 %r9, %r9, %r15;
                        selp.u32 %r15, 1, 0, %p3;
                        add.u32 %r8, %r8, %r15;
                    """);
            }
        }

        return sb.ToString();
    }

    // Thread 0 writes the chunk's two results: part[block] = first, part[groups · chunks + block] = second.
    private static string PartStore(string first, string second) => $$"""
            setp.ne.u32 %p1, %thr, 0;
            @%p1 bra DONE;
            mul.wide.u32 %rd4, %r2, 4;
            add.u64 %rd5, %rd_part, %rd4;
            st.global.f32 [%rd5], {{first}};
            mul.lo.u32 %r16, %s_groups, %s_chunks;
            mul.wide.u32 %rd6, %r16, 4;
            add.u64 %rd5, %rd5, %rd6;
            st.global.f32 [%rd5], {{second}};
        DONE:
            ret;
        }

        """;

    // Merges (count %r7, mean %f3, M2 %f4) into (count %r5, mean %f1, M2 %f2): n = na + nb, δ = mean_b − mean_a,
    // mean = mean_a + δ · nb / n, M2 = M2_a + (M2_b + δ² · na · nb / n); nothing when n = 0. Exact for na = 0 (mean_b, M2_b).
    private static string ChanMerge() => """
            add.u32 %r9, %r5, %r7;
            cvt.rn.f32.u32 %f20, %r5;
            cvt.rn.f32.u32 %f21, %r7;
            cvt.rn.f32.u32 %f22, %r9;
            sub.rn.f32 %f23, %f3, %f1;
            div.rn.f32 %f24, %f21, %f22;
            fma.rn.f32 %f25, %f23, %f24, %f1;
            mul.rn.f32 %f26, %f23, %f23;
            mul.rn.f32 %f26, %f26, %f20;
            fma.rn.f32 %f26, %f26, %f24, %f4;
            add.rn.f32 %f26, %f2, %f26;
            setp.ne.u32 %p6, %r9, 0;
            selp.f32 %f1, %f25, %f1, %p6;
            selp.f32 %f2, %f26, %f2, %p6;
            mov.u32 %r5, %r9;
        """;

    // ------------------------------------------------------------------ embeddings

    /// <summary>
    /// Row index of element i, an int32 (the device's index type, plan 37, T1b) clamped to [0, maxindex]: %r8 = table
    /// offset, element address in %rd3.
    /// </summary>
    private const string TableIndex = """
        div.u32 %r5, %i, %s_dim;
        rem.u32 %r6, %i, %s_dim;
        mul.wide.u32 %rd1, %r5, 4;
        add.u64 %rd2, %b_indices, %rd1;
        ld.global.s32 %r7, [%rd2];
        max.s32 %r7, %r7, 0;
        min.u32 %r7, %r7, %s_maxindex;
        mad.lo.u32 %r8, %r7, %s_dim, %r6;
        mul.wide.u32 %rd3, %r8, 4;
        """;

    private static void Embedding(StringBuilder sb)
    {
        Elementwise(sb, "gather_f32", ["table", "indices", "y"], [("u32", "dim"), ("u32", "maxindex")],
            TableIndex + """
            add.u64 %rd3, %b_table, %rd3;
            ld.global.f32 %f2, [%rd3];
            st.global.f32 [%a_y], %f2;
            """);

        // float32 ids made int32 words for a kernel that reads index words (the gather, the penalties' history): each as the
        // CPU reads an index (CpuBackend.IndicesOf: truncated toward zero, NaN as -1), saturating at int32's ends (cvt.rzi),
        // where a Copy would round.
        Elementwise(sb, "index_words_f32", ["x", "y"], [], """
            ld.global.f32 %f1, [%a_x];
            cvt.rzi.s32.f32 %r5, %f1;
            setp.nan.f32 %p1, %f1, %f1;
            selp.s32 %r5, -1, %r5, %p1;
            st.global.s32 [%a_y], %r5;
            """);

        // After a gather over float32 ids made int32 words (index_words_f32):
        // each row whose float id the CPU reads as outside the table (NaN, -1 or below, the vocabulary or past it) made a zero
        // row, as the CPU's gather gives it. Element i: its row's id above -1 (false for NaN) and its word below the vocabulary
        // keep the gathered value; else 0.
        Elementwise(sb, "gather_outside_zero_f32", ["ids", "words", "y"], [("u32", "dim"), ("u32", "vocab")], """
            div.u32 %r5, %i, %s_dim;
            mul.wide.u32 %rd1, %r5, 4;
            add.u64 %rd2, %b_ids, %rd1;
            ld.global.f32 %f1, [%rd2];
            add.u64 %rd3, %b_words, %rd1;
            ld.global.u32 %r6, [%rd3];
            setp.gt.f32 %p1, %f1, 0fBF800000;
            setp.lt.u32 %p2, %r6, %s_vocab;
            and.pred %p3, %p1, %p2;
            @!%p3 st.global.f32 [%a_y], 0f00000000;
            """);

        // One-hot rows: element i is 1 where its column equals its row's int32 index, else 0 (an index outside the columns
        // gives a zero row, as the CPU's; maxindex is not read).
        Elementwise(sb, "one_hot_f32", ["indices", "y"], [("u32", "dim"), ("u32", "maxindex")], """
            div.u32 %r5, %i, %s_dim;
            rem.u32 %r6, %i, %s_dim;
            mul.wide.u32 %rd1, %r5, 4;
            add.u64 %rd2, %b_indices, %rd1;
            ld.global.s32 %r7, [%rd2];
            setp.eq.s32 %p1, %r7, %r6;
            selp.f32 %f2, 0f3F800000, 0f00000000, %p1;
            st.global.f32 [%a_y], %f2;
            """);

        // y[i] = x[i] between float32 and int32 (plan 37, T1b: the dispatcher's index conversions and a decoding context's
        // positions in the index type), as Vulkan's: a float truncated toward zero (saturating, NaN to 0), an integer rounded
        // to the nearest float. One thread per element.
        Elementwise(sb, "convert_f32_i32", ["x", "y"], [], """
            ld.global.f32 %f1, [%a_x];
            cvt.rzi.s32.f32 %r5, %f1;
            st.global.s32 [%a_y], %r5;
            """);

        Elementwise(sb, "convert_i32_f32", ["x", "y"], [], """
            ld.global.s32 %r5, [%a_x];
            cvt.rn.f32.s32 %f1, %r5;
            st.global.f32 [%a_y], %f1;
            """);

        // dtable[indices[i], :] += dy[i, :] in a fixed order, no atomics (rule 86): each id's rows are added in position
        // order, as the CPU and Vulkan add them, so the gradient is the same bit for bit run to run and device to device.
        // First pass, one thread per position: the next position with the same id (count when none) in the low 31 bits,
        // the top bit set when no earlier position has it (the chain's head). The block reads the ids a block's width at a
        // time into shared memory (coalesced) and every thread compares its own against them there; a thread stops
        // comparing once it has found the next copy (it has then seen every earlier position). Every thread meets each
        // barrier, the ones past the positions too. The ids are compared as they lie: an id outside the table (negative,
        // or past maxindex, which is not read here) chains only with its own repeats, and the walk skips its chain.
        sb.Append(CultureInfo.InvariantCulture, $$"""
            .visible .entry scatter_chain_u32(
                .param .u64 p_indices,
                .param .u64 p_chain,
                .param .u32 p_count,
                .param .u32 p_maxindex,
                .param .u32 p_n
            )
            {{EntryOpen()}}
                .reg .pred %p<8>;
                .reg .f32 %f<4>;
                .reg .b32 %r<24>;
                .reg .b64 %rd<8>;
                .shared .align 4 .u32 ids[1024];
                ld.param.u64 %rd1, [p_indices];
                cvta.to.global.u64 %rd1, %rd1;
                ld.param.u64 %rd2, [p_chain];
                cvta.to.global.u64 %rd2, %rd2;
                ld.param.u32 %r1, [p_count];
                mov.u32 %r3, %tid.x;
                mov.u32 %r4, %ntid.x;
                mov.u32 %r5, %ctaid.x;
                mad.lo.u32 %r6, %r5, %r4, %r3;
                setp.lt.u32 %p1, %r6, %r1;
                mov.u32 %r7, 0xFFFFFFFF;
                @!%p1 bra OWN_DONE;
                mul.wide.u32 %rd3, %r6, 4;
                add.u64 %rd4, %rd1, %rd3;
                ld.global.s32 %r7, [%rd4];
            OWN_DONE:
                mov.u32 %r8, 0x80000000;
                mov.u32 %r9, %r1;
                mov.u32 %r10, 0;
                mov.u32 %r17, ids;
            TILE:
                setp.ge.u32 %p2, %r10, %r1;
                @%p2 bra LINK;
                add.u32 %r11, %r10, %r3;
                setp.lt.u32 %p3, %r11, %r1;
                mov.u32 %r12, 0xFFFFFFFF;
                @!%p3 bra STORE;
                mul.wide.u32 %rd5, %r11, 4;
                add.u64 %rd6, %rd1, %rd5;
                ld.global.s32 %r12, [%rd6];
            STORE:
                shl.b32 %r13, %r3, 2;
                add.u32 %r14, %r17, %r13;
                st.shared.u32 [%r14], %r12;
                bar.sync 0;
                sub.u32 %r15, %r1, %r10;
                min.u32 %r15, %r15, %r4;
                @!%p1 bra SYNC;
                setp.lt.u32 %p4, %r9, %r1;
                @%p4 bra SYNC;
                mov.u32 %r16, 0;
            CMP:
                setp.ge.u32 %p5, %r16, %r15;
                @%p5 bra SYNC;
                shl.b32 %r18, %r16, 2;
                add.u32 %r19, %r17, %r18;
                ld.shared.u32 %r20, [%r19];
                add.u32 %r21, %r10, %r16;
                setp.ne.u32 %p6, %r20, %r7;
                @%p6 bra NEXT;
                setp.eq.u32 %p6, %r21, %r6;
                @%p6 bra NEXT;
                setp.lt.u32 %p7, %r21, %r6;
                @%p7 bra EARLIER;
                mov.u32 %r9, %r21;
                bra SYNC;
            EARLIER:
                mov.u32 %r8, 0;
            NEXT:
                add.u32 %r16, %r16, 1;
                bra CMP;
            SYNC:
                bar.sync 0;
                add.u32 %r10, %r10, %r4;
                bra TILE;
            LINK:
                @!%p1 bra DONE;
                or.b32 %r22, %r9, %r8;
                mul.wide.u32 %rd7, %r6, 4;
                add.u64 %rd7, %rd2, %rd7;
                st.global.u32 [%rd7], %r22;
            DONE:
                ret;
            }

            """);

        // Second pass, one thread per (position, column) of a chain's head: the table's value plus each of the id's rows in
        // position order, stored once (no other thread writes that element). A head whose id is outside the table (negative,
        // or past maxindex as an unsigned number) adds nothing, as the CPU's scatter-add skips it.
        Elementwise(sb, "scatter_walk_f32", ["dy", "chain", "indices", "dtable"], [("u32", "dim"), ("u32", "maxindex"), ("u32", "count")], """
            div.u32 %r5, %i, %s_dim;
            rem.u32 %r6, %i, %s_dim;
            mul.wide.u32 %rd1, %r5, 4;
            add.u64 %rd2, %b_chain, %rd1;
            ld.global.u32 %r7, [%rd2];
            and.b32 %r8, %r7, 0x80000000;
            setp.eq.u32 %p1, %r8, 0;
            @%p1 bra WALKED;
            add.u64 %rd3, %b_indices, %rd1;
            ld.global.s32 %r9, [%rd3];
            setp.gt.u32 %p3, %r9, %s_maxindex;
            @%p3 bra WALKED;
            mad.lo.u32 %r10, %r9, %s_dim, %r6;
            mul.wide.u32 %rd4, %r10, 4;
            add.u64 %rd4, %b_dtable, %rd4;
            ld.global.f32 %f2, [%rd4];
            mov.u32 %r11, %r5;
            WALK:
            mad.lo.u32 %r12, %r11, %s_dim, %r6;
            mul.wide.u32 %rd5, %r12, 4;
            add.u64 %rd5, %b_dy, %rd5;
            ld.global.f32 %f3, [%rd5];
            add.rn.f32 %f2, %f2, %f3;
            mul.wide.u32 %rd6, %r11, 4;
            add.u64 %rd6, %b_chain, %rd6;
            ld.global.u32 %r13, [%rd6];
            and.b32 %r11, %r13, 0x7FFFFFFF;
            setp.lt.u32 %p2, %r11, %s_count;
            @%p2 bra WALK;
            st.global.f32 [%rd4], %f2;
            WALKED:
            """);
    }

    // ------------------------------------------------------------------ convolution and pooling

    private static readonly (string, string)[] ConvParams =
    [
        ("u32", "C"), ("u32", "H"), ("u32", "W"), ("u32", "KW"), ("u32", "SH"), ("u32", "SW"), ("u32", "PH"), ("u32", "PW"),
        ("u32", "OW"), ("u32", "patch"), ("u32", "khkw"), ("u32", "ohow"), ("u32", "DH"), ("u32", "DW"),
    ];

    /// <summary>Decodes column-matrix element i (window position (kh, kw) dilated by DH, DW); leaves %p1 = inside the image and %r17 = flat input index.</summary>
    private const string PatchIndex = """
        div.u32 %r5, %i, %s_patch;
        rem.u32 %r6, %i, %s_patch;
        div.u32 %r7, %r5, %s_ohow;
        rem.u32 %r8, %r5, %s_ohow;
        div.u32 %r9, %r8, %s_OW;
        rem.u32 %r10, %r8, %s_OW;
        div.u32 %r11, %r6, %s_khkw;
        rem.u32 %r12, %r6, %s_khkw;
        div.u32 %r13, %r12, %s_KW;
        rem.u32 %r14, %r12, %s_KW;
        mul.lo.u32 %r18, %r13, %s_DH;
        mad.lo.s32 %r15, %r9, %s_SH, %r18;
        sub.s32 %r15, %r15, %s_PH;
        mul.lo.u32 %r19, %r14, %s_DW;
        mad.lo.s32 %r16, %r10, %s_SW, %r19;
        sub.s32 %r16, %r16, %s_PW;
        setp.lt.u32 %p1, %r15, %s_H;
        setp.lt.and.u32 %p1, %r16, %s_W, %p1;
        mad.lo.u32 %r17, %r7, %s_C, %r11;
        mad.lo.u32 %r17, %r17, %s_H, %r15;
        mad.lo.u32 %r17, %r17, %s_W, %r16;
        mul.wide.u32 %rd1, %r17, 4;
        """;

    private static void Convolution(StringBuilder sb)
    {
        Elementwise(sb, "im2col_f32", ["x", "cols"], ConvParams,
            PatchIndex + $"""
            mov.f32 %f1, {Zero};
            @!%p1 bra STORE;
            add.u64 %rd2, %b_x, %rd1;
            ld.global.f32 %f1, [%rd2];
            STORE:
            st.global.f32 [%a_cols], %f1;
            """);

        // One thread per input element (n, c, ih, iw), gathering the column entries that read it (rule 86: no atomics, a
        // fixed order): the windows in position order (oh, then ow, rising: kh, then kw, falling), added to dx's value as
        // the CPU's fold adds them, so the sums are the CPU's bits.
        Elementwise(sb, "col2im_f32", ["dcols", "dx"],
            [("u32", "C"), ("u32", "H"), ("u32", "W"), ("u32", "KH"), ("u32", "KW"), ("u32", "SH"), ("u32", "SW"), ("u32", "PH"), ("u32", "PW"),
             ("u32", "OH"), ("u32", "OW"), ("u32", "patch"), ("u32", "DH"), ("u32", "DW")],
            """
            div.u32 %r5, %i, %s_W;
            rem.u32 %r6, %i, %s_W;
            div.u32 %r7, %r5, %s_H;
            rem.u32 %r8, %r5, %s_H;
            div.u32 %r9, %r7, %s_C;
            rem.u32 %r10, %r7, %s_C;
            ld.global.f32 %f1, [%a_dx];
            mul.lo.u32 %r11, %r9, %s_OH;
            mul.lo.u32 %r12, %r10, %s_KH;
            add.u32 %r24, %r8, %s_PH;
            add.u32 %r25, %r6, %s_PW;
            mov.u32 %r13, %s_KH;
            C2I_KH:
            setp.eq.u32 %p1, %r13, 0;
            @%p1 bra C2I_DONE;
            sub.u32 %r13, %r13, 1;
            mul.lo.u32 %r14, %r13, %s_DH;
            sub.s32 %r15, %r24, %r14;
            setp.lt.s32 %p2, %r15, 0;
            @%p2 bra C2I_KH;
            rem.u32 %r16, %r15, %s_SH;
            setp.ne.u32 %p2, %r16, 0;
            @%p2 bra C2I_KH;
            div.u32 %r16, %r15, %s_SH;
            setp.ge.u32 %p2, %r16, %s_OH;
            @%p2 bra C2I_KH;
            add.u32 %r17, %r11, %r16;
            mul.lo.u32 %r17, %r17, %s_OW;
            add.u32 %r18, %r12, %r13;
            mul.lo.u32 %r18, %r18, %s_KW;
            mov.u32 %r19, %s_KW;
            C2I_KW:
            setp.eq.u32 %p3, %r19, 0;
            @%p3 bra C2I_KH;
            sub.u32 %r19, %r19, 1;
            mul.lo.u32 %r20, %r19, %s_DW;
            sub.s32 %r21, %r25, %r20;
            setp.lt.s32 %p4, %r21, 0;
            @%p4 bra C2I_KW;
            rem.u32 %r22, %r21, %s_SW;
            setp.ne.u32 %p4, %r22, 0;
            @%p4 bra C2I_KW;
            div.u32 %r22, %r21, %s_SW;
            setp.ge.u32 %p4, %r22, %s_OW;
            @%p4 bra C2I_KW;
            add.u32 %r23, %r17, %r22;
            mad.lo.u32 %r23, %r23, %s_patch, %r18;
            add.u32 %r23, %r23, %r19;
            mul.wide.u32 %rd2, %r23, 4;
            add.u64 %rd2, %b_dcols, %rd2;
            ld.global.f32 %f2, [%rd2];
            add.rn.f32 %f1, %f1, %f2;
            bra C2I_KW;
            C2I_DONE:
            st.global.f32 [%a_dx], %f1;
            """);

        // One thread per output (n, c, oh, ow): scan the window, keep the first maximum.
        Elementwise(sb, "maxpool_f32", ["x", "y", "argmax"],
            [("u32", "H"), ("u32", "W"), ("u32", "KH"), ("u32", "KW"), ("u32", "SH"), ("u32", "SW"), ("u32", "PH"), ("u32", "PW"), ("u32", "OW"), ("u32", "ohow")],
            $"""
            div.u32 %r5, %i, %s_ohow;
            rem.u32 %r6, %i, %s_ohow;
            div.u32 %r7, %r6, %s_OW;
            rem.u32 %r8, %r6, %s_OW;
            mul.lo.u32 %r18, %s_H, %s_W;
            mul.lo.u32 %r18, %r18, %r5;
            mov.f32 %f1, {NegInf};
            mov.u32 %r20, %r18;
            mov.u32 %r9, 0;
            KH_LOOP:
            setp.ge.u32 %p1, %r9, %s_KH;
            @%p1 bra WINDOW_END;
            mad.lo.s32 %r10, %r7, %s_SH, %r9;
            sub.s32 %r10, %r10, %s_PH;
            setp.ge.u32 %p2, %r10, %s_H;
            @%p2 bra KH_NEXT;
            mov.u32 %r11, 0;
            KW_LOOP:
            setp.ge.u32 %p1, %r11, %s_KW;
            @%p1 bra KH_NEXT;
            mad.lo.s32 %r12, %r8, %s_SW, %r11;
            sub.s32 %r12, %r12, %s_PW;
            setp.ge.u32 %p2, %r12, %s_W;
            @%p2 bra KW_NEXT;
            mad.lo.u32 %r13, %r10, %s_W, %r12;
            add.u32 %r13, %r13, %r18;
            mul.wide.u32 %rd1, %r13, 4;
            add.u64 %rd1, %b_x, %rd1;
            ld.global.f32 %f2, [%rd1];
            setp.gt.f32 %p3, %f2, %f1;
            selp.f32 %f1, %f2, %f1, %p3;
            selp.u32 %r20, %r13, %r20, %p3;
            KW_NEXT:
            add.u32 %r11, %r11, 1;
            bra KW_LOOP;
            KH_NEXT:
            add.u32 %r9, %r9, 1;
            bra KH_LOOP;
            WINDOW_END:
            st.global.f32 [%a_y], %f1;
            st.global.u32 [%a_argmax], %r20;
            """);

        // One thread per input element, gathering the gradients of the windows whose maximum it is (rule 86: no atomics, a
        // fixed order): the windows that hold it in output order (oh, then ow, rising), added to dx's value as the CPU adds them.
        Elementwise(sb, "maxpool_bwd_gather_f32", ["dy", "argmax", "dx"],
            [("u32", "H"), ("u32", "W"), ("u32", "KH"), ("u32", "KW"), ("u32", "SH"), ("u32", "SW"), ("u32", "PH"), ("u32", "PW"), ("u32", "OH"), ("u32", "OW")],
            """
            div.u32 %r5, %i, %s_W;
            rem.u32 %r6, %i, %s_W;
            div.u32 %r7, %r5, %s_H;
            rem.u32 %r8, %r5, %s_H;
            mul.lo.u32 %r9, %r7, %s_OH;
            ld.global.f32 %f1, [%a_dx];
            add.u32 %r20, %r8, %s_PH;
            add.u32 %r21, %r6, %s_PW;
            mov.u32 %r10, 0;
            MPB_Y:
            setp.ge.u32 %p1, %r10, %s_OH;
            @%p1 bra MPB_DONE;
            mul.lo.u32 %r11, %r10, %s_SH;
            setp.gt.u32 %p2, %r11, %r20;
            @%p2 bra MPB_DONE;
            sub.u32 %r12, %r20, %r11;
            setp.ge.u32 %p2, %r12, %s_KH;
            @%p2 bra MPB_Y_NEXT;
            add.u32 %r13, %r9, %r10;
            mul.lo.u32 %r13, %r13, %s_OW;
            mov.u32 %r14, 0;
            MPB_X:
            setp.ge.u32 %p3, %r14, %s_OW;
            @%p3 bra MPB_Y_NEXT;
            mul.lo.u32 %r15, %r14, %s_SW;
            setp.gt.u32 %p4, %r15, %r21;
            @%p4 bra MPB_Y_NEXT;
            sub.u32 %r16, %r21, %r15;
            setp.ge.u32 %p4, %r16, %s_KW;
            @%p4 bra MPB_X_NEXT;
            add.u32 %r17, %r13, %r14;
            mul.wide.u32 %rd1, %r17, 4;
            add.u64 %rd2, %b_argmax, %rd1;
            ld.global.u32 %r18, [%rd2];
            setp.ne.u32 %p4, %r18, %i;
            @%p4 bra MPB_X_NEXT;
            add.u64 %rd2, %b_dy, %rd1;
            ld.global.f32 %f2, [%rd2];
            add.rn.f32 %f1, %f1, %f2;
            MPB_X_NEXT:
            add.u32 %r14, %r14, 1;
            bra MPB_X;
            MPB_Y_NEXT:
            add.u32 %r10, %r10, 1;
            bra MPB_Y;
            MPB_DONE:
            st.global.f32 [%a_dx], %f1;
            """);

        // dx[argmax[i]] += dy[i] without the windows' geometry (callers that know it gather above instead).
        Elementwise(sb, "maxpool_bwd_f32", ["dy", "argmax", "dx"], [],
            """
            ld.global.u32 %r5, [%a_argmax];
            ld.global.f32 %f1, [%a_dy];
            mul.wide.u32 %rd1, %r5, 4;
            add.u64 %rd1, %b_dx, %rd1;
            atom.global.add.f32 %f2, [%rd1], %f1;
            """);
    }

    // ------------------------------------------------------------------ shape operations

    private static void ShapeKernels(StringBuilder sb)
    {
        // Output element i: decode coordinates right to left over 6 (right-aligned, 1-padded) dimensions.
        var scalars = new List<(string, string)>();
        for (int d = 0; d < MaxPermuteRank; d++)
        {
            scalars.Add(("u32", $"s{d}"));
        }

        for (int d = 0; d < MaxPermuteRank; d++)
        {
            scalars.Add(("u32", $"t{d}"));
        }

        scalars.Add(("u32", "accumulate"));
        var body = new StringBuilder("mov.u32 %r5, %i;\nmov.u32 %r6, 0;\n");
        for (int d = MaxPermuteRank - 1; d >= 0; d--)
        {
            body.AppendLine($"rem.u32 %r7, %r5, %s_s{d};");
            body.AppendLine($"div.u32 %r5, %r5, %s_s{d};");
            body.AppendLine($"mad.lo.u32 %r6, %r7, %s_t{d}, %r6;");
        }

        body.Append("""
            mul.wide.u32 %rd1, %r6, 4;
            add.u64 %rd1, %b_x, %rd1;
            ld.global.f32 %f1, [%rd1];
            setp.eq.u32 %p1, %s_accumulate, 0;
            @%p1 bra STORE;
            ld.global.f32 %f2, [%a_y];
            add.f32 %f1, %f1, %f2;
            STORE:
            st.global.f32 [%a_y], %f1;
            """);
        Elementwise(sb, "permute_f32", ["x", "y"], [.. scalars], body.ToString());

        Elementwise(sb, "copy2d_f32", ["src", "dst"],
            [("u32", "srcoff"), ("u32", "srcstride"), ("u32", "dstoff"), ("u32", "dststride"), ("u32", "cols"), ("u32", "accumulate")],
            """
            div.u32 %r5, %i, %s_cols;
            rem.u32 %r6, %i, %s_cols;
            mad.lo.u32 %r7, %r5, %s_srcstride, %r6;
            add.u32 %r7, %r7, %s_srcoff;
            mad.lo.u32 %r8, %r5, %s_dststride, %r6;
            add.u32 %r8, %r8, %s_dstoff;
            mul.wide.u32 %rd1, %r7, 4;
            add.u64 %rd1, %b_src, %rd1;
            mul.wide.u32 %rd2, %r8, 4;
            add.u64 %rd2, %b_dst, %rd2;
            ld.global.f32 %f1, [%rd1];
            setp.eq.u32 %p1, %s_accumulate, 0;
            @%p1 bra STORE;
            ld.global.f32 %f2, [%rd2];
            add.f32 %f1, %f1, %f2;
            STORE:
            st.global.f32 [%rd2], %f1;
            """);

        // y[o, j] (+)= scale * Σ_d x[o, d, j]; one thread per output element.
        Elementwise(sb, "sum_axis_f32", ["x", "y"], [("u32", "dim"), ("u32", "inner"), ("f32", "scale"), ("u32", "accumulate")],
            $"""
            div.u32 %r5, %i, %s_inner;
            rem.u32 %r6, %i, %s_inner;
            mul.lo.u32 %r7, %r5, %s_dim;
            mad.lo.u32 %r7, %r7, %s_inner, %r6;
            mul.wide.u32 %rd1, %r7, 4;
            add.u64 %rd1, %b_x, %rd1;
            mul.wide.u32 %rd2, %s_inner, 4;
            mov.f32 %f1, {Zero};
            mov.u32 %r8, 0;
            LOOP:
            setp.ge.u32 %p1, %r8, %s_dim;
            @%p1 bra LOOP_END;
            ld.global.f32 %f2, [%rd1];
            add.f32 %f1, %f1, %f2;
            add.u64 %rd1, %rd1, %rd2;
            add.u32 %r8, %r8, 1;
            bra LOOP;
            LOOP_END:
            mul.f32 %f1, %f1, %s_scale;
            setp.eq.u32 %p2, %s_accumulate, 0;
            @%p2 bra STORE;
            ld.global.f32 %f3, [%a_y];
            add.f32 %f1, %f1, %f3;
            STORE:
            st.global.f32 [%a_y], %f1;
            """);

        // y[o] (+)= scale * Σ_d x[o, d] when inner is 1 (a row sum, the common reduction over the last axis): one warp per
        // output row, its lanes reading consecutive elements (coalesced) and summing in a fixed butterfly order (rule 86),
        // where sum_axis_f32's thread-per-output loop reads each row serially with its neighbours a whole row apart.
        // Launched with n = rows · WarpLanes threads, so a warp's lanes share a row and leave together.
        Elementwise(sb, "sum_axis_rows_f32", ["x", "y"], [("u32", "dim"), ("f32", "scale"), ("u32", "accumulate")],
            $"""
            shr.u32 %r5, %i, 5;
            and.b32 %r6, %i, 31;
            mul.lo.u32 %r7, %r5, %s_dim;
            add.u32 %r7, %r7, %r6;
            mul.wide.u32 %rd1, %r7, 4;
            add.u64 %rd1, %b_x, %rd1;
            mov.f32 %f1, {Zero};
            mov.u32 %r8, %r6;
            SR_LOOP:
            setp.ge.u32 %p1, %r8, %s_dim;
            @%p1 bra SR_REDUCE;
            ld.global.f32 %f2, [%rd1];
            add.f32 %f1, %f1, %f2;
            add.u64 %rd1, %rd1, 128;
            add.u32 %r8, %r8, 32;
            bra SR_LOOP;
            SR_REDUCE:
            shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff;
            add.f32 %f1, %f1, %f2;
            shfl.sync.bfly.b32 %f2, %f1, 8, 31, 0xffffffff;
            add.f32 %f1, %f1, %f2;
            shfl.sync.bfly.b32 %f2, %f1, 4, 31, 0xffffffff;
            add.f32 %f1, %f1, %f2;
            shfl.sync.bfly.b32 %f2, %f1, 2, 31, 0xffffffff;
            add.f32 %f1, %f1, %f2;
            shfl.sync.bfly.b32 %f2, %f1, 1, 31, 0xffffffff;
            add.f32 %f1, %f1, %f2;
            setp.ne.u32 %p2, %r6, 0;
            @%p2 bra DONE;
            mul.f32 %f1, %f1, %s_scale;
            mul.wide.u32 %rd2, %r5, 4;
            add.u64 %rd2, %b_y, %rd2;
            setp.eq.u32 %p3, %s_accumulate, 0;
            @%p3 bra SR_STORE;
            ld.global.f32 %f3, [%rd2];
            add.f32 %f1, %f1, %f3;
            SR_STORE:
            st.global.f32 [%rd2], %f1;
            """);

        // dx[o, d, j] += scale * dy[o, j]; one thread per dx element.
        Elementwise(sb, "broadcast_axis_f32", ["dy", "dx"], [("u32", "diminner"), ("u32", "inner"), ("f32", "scale")],
            """
            div.u32 %r5, %i, %s_diminner;
            rem.u32 %r6, %i, %s_inner;
            mad.lo.u32 %r7, %r5, %s_inner, %r6;
            mul.wide.u32 %rd1, %r7, 4;
            add.u64 %rd1, %b_dy, %rd1;
            ld.global.f32 %f1, [%rd1];
            ld.global.f32 %f2, [%a_dx];
            fma.rn.f32 %f2, %f1, %s_scale, %f2;
            st.global.f32 [%a_dx], %f2;
            """);
    }

    // Element i's group (%r5) and its float32 word's byte (%rd1) of a run of `inner` elements a group.
    private const string GroupIndex = """
        div.u32 %r5, %i, %s_inner;
        rem.u32 %r5, %r5, %s_groups;
        mul.wide.u32 %rd1, %r5, 4;
        """;

    // y (+)= x · scale[g] + shift[g] (flags: 1 = has scale, 2 = has shift, 4 = accumulate into y); `stored`
    // (PtxKernels.StoredOperands): the flags' StoredFirst and StoredSecond say which of the scale and shift are kept as stored.
    private static void GroupScaleShift(StringBuilder sb, ElementGain? stored) =>
        Elementwise(sb, "group_scale_shift_f32", ["x", "scale", "shift", "y"], [("u32", "groups"), ("u32", "inner"), ("u32", "flags")],
            GroupIndex + $"""
            ld.global.f32 %f1, [%a_x];
            mov.f32 %f2, {One};
            mov.f32 %f3, {Zero};
            and.b32 %r6, %s_flags, 1;
            setp.eq.u32 %p1, %r6, 0;
            @%p1 bra NOSCALE;
            add.u64 %rd2, %b_scale, %rd1;
            {FlaggedLoad(stored, StoredFirst, "%r7", "%p2", "%r5", "%rd4", "%b_scale", "%rd2", "%f2")}
            NOSCALE:
            and.b32 %r6, %s_flags, 2;
            setp.eq.u32 %p1, %r6, 0;
            @%p1 bra NOSHIFT;
            add.u64 %rd3, %b_shift, %rd1;
            {FlaggedLoad(stored, StoredSecond, "%r7", "%p3", "%r5", "%rd5", "%b_shift", "%rd3", "%f3")}
            NOSHIFT:
            fma.rn.f32 %f4, %f1, %f2, %f3;
            and.b32 %r6, %s_flags, 4;
            setp.eq.u32 %p1, %r6, 0;
            @%p1 bra STORE;
            ld.global.f32 %f5, [%a_y];
            add.f32 %f4, %f4, %f5;
            STORE:
            st.global.f32 [%a_y], %f4;
            """, ValueRegisters(stored));
}
