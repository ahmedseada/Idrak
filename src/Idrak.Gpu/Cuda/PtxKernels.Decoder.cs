// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;

namespace Idrak.Gpu.Cuda;

// PTX for decoder-only language model layers: RMS normalization and rotary position embeddings.
internal static partial class PtxKernels
{
    /// <summary>The most scale groups a grouped int8 row the fused heads' pass writes (norm_rope_heads_f32's flags bits 12 to 15) holds.</summary>
    internal const int NormRopeGroups = 16;

    /// <summary>Threads of a <c>softmax_ce_rows_f32</c> block (a vocabulary-wide row: more loads in flight than <see cref="RowThreads"/>).</summary>
    public const int SoftmaxCrossEntropyThreads = RowThreads * 4;

    public static readonly string[] DecoderNames =["rms_norm_f32", "rms_norm_backward_f32", "rope_f32", "rms_norm_affine_f32", "gated_act_f32", "gated_act_quant_f32", "gated_act_quant2_f32", "gated_act_bwd_f32", "add_rms_norm_affine_f32", "rms_norm_affine_f32_v4", "add_rms_norm_affine_f32_v4", "add_rms_norm_affine_quant_f32_v4", "add_rms_norm_affine_quant2_f32_v4", "rms_norm_rope_f32", "rms_norm_rope2_f32", "softmax_ce_rows_f32", "norm_rope_heads_f32", "norm_rope_heads_warps_f32"];

    // A row kernel's start: the row's first value's byte offset in %rd1.
    private const string NormRowStart = """
        mul.lo.u32 %r5, %row, %s_cols;
        mul.wide.u32 %rd1, %r5, 4;
        """;

    private static void BuildDecoder(StringBuilder sb)
    {
        const string RowStart = NormRowStart;

        // y = x · inv, inv = 1 / sqrt(mean(x²) + eps) per row (stored for the backward pass): one block per row.
        RowBlock(sb, "rms_norm_f32", ["x", "y", "inv"], [("u32", "cols"), ("f32", "eps")],
            RowStart + $"""
            add.u64 %rd2, %b_x, %rd1;
            add.u64 %rd3, %b_y, %rd1;
            sub.u64 %rd6, %rd3, %rd2;
            cvt.rn.f32.u32 %f10, %s_cols;
            mov.f32 %f1, {Zero};
            """ + "\n" + StridedLoop("RS", "%rd2", "%s_cols", "fma.rn.f32 %f1, %f2, %f2, %f1;") + "\n"
            + BlockReduce("RSUM", "%f1", "add", Zero) + "\n" + """
            div.rn.f32 %f1, %f1, %f10;
            add.f32 %f1, %f1, %s_eps;
            sqrt.rn.f32 %f1, %f1;
            rcp.rn.f32 %f1, %f1;
            setp.eq.u32 %p5, %tx, 0;
            @%p5 st.global.f32 [%a_inv], %f1;
            """ + "\n" + StridedLoop("RW", "%rd2", "%s_cols", """
            mul.f32 %f2, %f2, %f1;
            add.u64 %rd7, %rd5, %rd6;
            st.global.f32 [%rd7], %f2;
            """));

        // dx += inv · (dy - y · mean(dy · y)) per row (y is the normalized output): one block per row.
        RowBlock(sb, "rms_norm_backward_f32", ["dy", "y", "inv", "dx"], [("u32", "cols")],
            RowStart + $"""
            add.u64 %rd2, %b_dy, %rd1;
            add.u64 %rd3, %b_y, %rd1;
            sub.u64 %rd6, %rd3, %rd2;
            add.u64 %rd4, %b_dx, %rd1;
            sub.u64 %rd8, %rd4, %rd2;
            cvt.rn.f32.u32 %f10, %s_cols;
            mov.f32 %f1, {Zero};
            """ + "\n" + StridedLoop("RD", "%rd2", "%s_cols", """
            add.u64 %rd7, %rd5, %rd6;
            ld.global.f32 %f3, [%rd7];
            fma.rn.f32 %f1, %f2, %f3, %f1;
            """) + "\n" + BlockReduce("RDOT", "%f1", "add", Zero) + "\n" + """
            div.rn.f32 %f1, %f1, %f10;
            ld.global.f32 %f6, [%a_inv];
            """ + "\n" + StridedLoop("RB", "%rd2", "%s_cols", """
            add.u64 %rd7, %rd5, %rd6;
            ld.global.f32 %f3, [%rd7];
            mul.f32 %f4, %f3, %f1;
            sub.f32 %f4, %f2, %f4;
            mul.f32 %f4, %f4, %f6;
            add.u64 %rd9, %rd5, %rd8;
            ld.global.f32 %f5, [%rd9];
            add.f32 %f5, %f5, %f4;
            st.global.f32 [%rd9], %f5;
            """));

        // y = x · inv · (gain + offset): normalization and gain in one pass (inference), one block per row.
        // Token cross-entropy per row (language-model training): loss[r] = w_r · (logsumexp(x_r) - x_r[t_r]), and x_r is
        // replaced by its gradient scale · w_r · (softmax(x_r) - onehot(t_r)). One block per row; every thread reads the
        // target logit before the block reductions (which synchronize) and the rewrite after them.
        RowBlock(sb, "softmax_ce_rows_f32", ["x", "targets", "weights", "losses"], [("u32", "cols"), ("f32", "scale")],
            RowStart + $"""
            add.u64 %rd2, %b_x, %rd1;
            ld.global.f32 %f20, [%a_weights];
            ld.global.f32 %f21, [%a_targets];
            cvt.rzi.u32.f32 %r20, %f21;
            mul.wide.u32 %rd8, %r20, 4;
            add.u64 %rd8, %rd8, %rd2;
            ld.global.f32 %f22, [%rd8];
            mov.f32 %f1, {NegInf};
            """ + "\n" + StridedLoop("CM", "%rd2", "%s_cols", "max.f32 %f1, %f1, %f2;") + "\n"
            + BlockReduce("CMAX", "%f1", "max", NegInf) + "\n" + $"""
            mov.f32 %f3, {Zero};
            """ + "\n" + StridedLoop("CS", "%rd2", "%s_cols", $"""
            sub.f32 %f4, %f2, %f1;
            mul.f32 %f4, %f4, {Log2E};
            ex2.approx.ftz.f32 %f4, %f4;
            add.f32 %f3, %f3, %f4;
            """) + "\n" + BlockReduce("CSUM", "%f3", "add", Zero) + "\n" + $"""
            lg2.approx.f32 %f5, %f3;
            fma.rn.f32 %f5, %f5, {Ln2}, %f1;
            setp.eq.u32 %p9, %tx, 0;
            sub.f32 %f7, %f5, %f22;
            mul.f32 %f7, %f7, %f20;
            @%p9 st.global.f32 [%a_losses], %f7;
            mul.f32 %f6, %f20, %s_scale;
            """ + "\n" + StridedLoop("CW", "%rd2", "%s_cols", $"""
            sub.f32 %f4, %f2, %f5;
            mul.f32 %f4, %f4, {Log2E};
            ex2.approx.ftz.f32 %f4, %f4;
            setp.eq.u32 %p10, %r6, %r20;
            @%p10 sub.f32 %f4, %f4, 0f3F800000;
            mul.f32 %f4, %f4, %f6;
            st.global.f32 [%rd5], %f4;
            """), maxThreads: SoftmaxCrossEntropyThreads);

        // y = x · inv · (gain + offset): normalization and gain in one pass (inference), one block per row, its values
        // held in registers (RegisterNorm).
        sb.AppendLine(".extern .shared .align 4 .b8 norm_chunks[];");
        RegisterNorm(sb, "rms_norm_affine_f32", residual: false);
        RegisterNorm(sb, "rms_norm_affine_f32", residual: false, vector: true);

        // sum = a + b (the residual addition, kept), y = sum · inv · (gain + offset): one block per row.
        RegisterNorm(sb, "add_rms_norm_affine_f32", residual: true);
        RegisterNorm(sb, "add_rms_norm_affine_f32", residual: true, vector: true);
        RegisterNorm(sb, "add_rms_norm_affine_quant_f32", residual: true, vector: true, quant: true);
        RegisterNorm(sb, "add_rms_norm_affine_quant2_f32", residual: true, vector: true, quant: true, digits: 2);

        NormRopeKernels(sb, RowStart);

        // act(gate), act'(gate) and the up side's function and slope (GatedActivation, below).
        string activation = GatedActivation;

        // y = act(gate) · up.
        Elementwise(sb, "gated_act_f32", ["gate", "up", "y"], [("u32", "kind")],
            """
            ld.global.f32 %f1, [%a_gate];
            ld.global.f32 %f2, [%a_up];
            """ + "\n" + activation + "\n" + """
            mul.f32 %f5, %f5, %f19;
            st.global.f32 [%a_y], %f5;
            """);

        // y = act(gate) · up as gated_act_f32 computes it, each output also rounded to int8 as the described lane's
        // DescribedQuant rounds x (WarpRounding, a value a lane: p_wk a multiple of 32 and the launch's blocks whole warps),
        // for the product after it (CudaBackend.GatedRounded). "2": x as two digits.
        foreach (int digits in (ReadOnlySpan<int>)[1, 2])
        {
            Elementwise(sb, digits == 1 ? "gated_act_quant_f32" : "gated_act_quant2_f32", ["gate", "up", "y", .. WarpRoundingPointers],
                [("u32", "kind"), .. WarpRoundingScalars],
                """
                ld.global.f32 %f1, [%a_gate];
                ld.global.f32 %f2, [%a_up];
                """ + "\n" + activation + "\n" + """
                mul.f32 %f5, %f5, %f19;
                st.global.f32 [%a_y], %f5;
                """ + "\n" + WarpRounding("%f5", "%i", digits, "GQ"), WarpRoundingRegisters);
        }

        // dgate += dy · up · act'(gate) (flags & 1), dup += dy · act(gate) (flags & 2); flags & 4 / 8: written (= instead of +=).
        Elementwise(sb, "gated_act_bwd_f32", ["gate", "up", "dy", "dgate", "dup"], [("u32", "kind"), ("u32", "flags")],
            """
            ld.global.f32 %f1, [%a_gate];
            ld.global.f32 %f2, [%a_up];
            ld.global.f32 %f13, [%a_dy];
            """ + "\n" + activation + "\n" + """
            and.b32 %r5, %s_flags, 1;
            setp.eq.u32 %p7, %r5, 0;
            @%p7 bra NO_DGATE;
            mul.f32 %f14, %f13, %f19;
            mov.f32 %f15, 0f00000000;
            and.b32 %r6, %s_flags, 4;
            setp.eq.u32 %p8, %r6, 0;
            @%p8 ld.global.f32 %f15, [%a_dgate];
            fma.rn.f32 %f15, %f14, %f6, %f15;
            st.global.f32 [%a_dgate], %f15;
            NO_DGATE:
            and.b32 %r5, %s_flags, 2;
            setp.eq.u32 %p7, %r5, 0;
            @%p7 bra NO_DUP;
            mov.f32 %f16, 0f00000000;
            and.b32 %r6, %s_flags, 8;
            setp.eq.u32 %p8, %r6, 0;
            @%p8 ld.global.f32 %f16, [%a_dup];
            mul.f32 %f18, %f5, %f17;
            fma.rn.f32 %f16, %f13, %f18, %f16;
            st.global.f32 [%a_dup], %f16;
            NO_DUP:
            """);

        // Rotary embedding of x [rows = batch·steps·heads, dim]: one thread per (row, pair). The pair of pair index p is
        // (2p, 2p+1) when interleaved, else (p, p + half). y must already hold x (dimensions beyond 2·half pass through).
        // sign = -1 applies the inverse rotation (the backward pass).
        Elementwise(sb, "rope_f32", ["x", "y", "cos", "sin", "positions"],
            [("u32", "heads"), ("u32", "steps"), ("u32", "dim"), ("u32", "half"), ("u32", "interleaved"), ("f32", "sign")], """
            div.u32 %r5, %i, %s_half;
            rem.u32 %r6, %i, %s_half;
            div.u32 %r7, %r5, %s_heads;
            rem.u32 %r7, %r7, %s_steps;
            mul.wide.u32 %rd1, %r7, 4;
            add.u64 %rd2, %b_positions, %rd1;
            ld.global.f32 %f1, [%rd2];
            cvt.rzi.u32.f32 %r8, %f1;
            mad.lo.u32 %r9, %r8, %s_half, %r6;
            mul.wide.u32 %rd3, %r9, 4;
            add.u64 %rd4, %b_cos, %rd3;
            ld.global.f32 %f2, [%rd4];
            add.u64 %rd4, %b_sin, %rd3;
            ld.global.f32 %f3, [%rd4];
            mul.f32 %f3, %f3, %s_sign;
            setp.ne.u32 %p1, %s_interleaved, 0;
            shl.b32 %r10, %r6, 1;
            add.u32 %r11, %r10, 1;
            add.u32 %r13, %r6, %s_half;
            selp.u32 %r14, %r10, %r6, %p1;
            selp.u32 %r15, %r11, %r13, %p1;
            mul.lo.u32 %r16, %r5, %s_dim;
            add.u32 %r14, %r14, %r16;
            add.u32 %r15, %r15, %r16;
            mul.wide.u32 %rd5, %r14, 4;
            mul.wide.u32 %rd6, %r15, 4;
            add.u64 %rd7, %b_x, %rd5;
            ld.global.f32 %f4, [%rd7];
            add.u64 %rd7, %b_x, %rd6;
            ld.global.f32 %f5, [%rd7];
            mul.f32 %f6, %f5, %f3;
            neg.f32 %f6, %f6;
            fma.rn.f32 %f6, %f4, %f2, %f6;
            mul.f32 %f7, %f4, %f3;
            fma.rn.f32 %f7, %f5, %f2, %f7;
            add.u64 %rd8, %b_y, %rd5;
            st.global.f32 [%rd8], %f6;
            add.u64 %rd8, %b_y, %rd6;
            st.global.f32 [%rd8], %f7;
            """);
    }

    // The q / k norms with the rotation (rms_norm_rope_f32, rms_norm_rope2_f32, norm_rope_heads_f32 and its warp-a-head form):
    // with `stored` (StoredGainNorms' module), the same kernels over gains kept as stored in a per-element type, each gain
    // value read from its own bytes and made float32 in registers by the element's read (StoredGainLoads) where the float32
    // gain's is loaded, nothing else changed.
    private static void NormRopeKernels(StringBuilder sb, string rowStart, ElementGain? stored = null)
    {
        // A gain value's load into `target` at byte `offset` of a float32 gain (`when`: its predicate, or ""): the float32
        // load, or the element read of the gain kept as stored (StoredGainLoad).
        string GainLoad(string offset, string target, string when = "") => stored is { } read ? StoredGainLoad(offset, target, when, read) : $"""
            add.u64 %rd7, {offset}, %b_gain;
            {when}ld.global.f32 {target}, [%rd7];
            """;
        string? Registers(string? own) => stored is not { } read ? own : own is null ? StoredGainRegisters(read) : own + "\n" + StoredGainRegisters(read);
        void Block(string name, string[] pointers, (string Type, string Name)[] scalars, string text, string? registers = null) =>
            RowBlock(sb, name, pointers, scalars, text, registers: Registers(registers));
        void Warps(string name, string[] pointers, (string Type, string Name)[] scalars, string text, string? registers = null) =>
            RowWarps(sb, name, pointers, scalars, text, Registers(registers));

        // RMS normalization with gain of each head's vector, then the rotary embedding (as rope_f32) in one pass: rows
        // are batch·steps·heads vectors of cols values; the row's position is positions[(row / heads) % steps].
        Block("rms_norm_rope_f32", ["x", "gain", "cos", "sin", "positions", "y"],
            [("u32", "cols"), ("f32", "eps"), ("f32", "offset"), ("u32", "heads"), ("u32", "steps"), ("u32", "half"), ("u32", "interleaved")],
            rowStart + $"""
            add.u64 %rd2, %b_x, %rd1;
            add.u64 %rd3, %b_y, %rd1;
            cvt.rn.f32.u32 %f10, %s_cols;
            mov.f32 %f1, {Zero};
            """ + "\n" + StridedLoop("RS", "%rd2", "%s_cols", "fma.rn.f32 %f1, %f2, %f2, %f1;") + "\n"
            + BlockReduce("RSUM", "%f1", "add", Zero) + "\n" + $"""
            div.rn.f32 %f1, %f1, %f10;
            add.f32 %f1, %f1, %s_eps;
            sqrt.rn.f32 %f1, %f1;
            rcp.rn.f32 %f1, %f1;
            div.u32 %r7, %row, %s_heads;
            rem.u32 %r7, %r7, %s_steps;
            mul.wide.u32 %rd4, %r7, 4;
            add.u64 %rd4, %rd4, %b_positions;
            ld.global.f32 %f4, [%rd4];
            cvt.rzi.u32.f32 %r8, %f4;
            mul.lo.u32 %r8, %r8, %s_half;
            setp.ne.u32 %p6, %s_interleaved, 0;
            mov.u32 %r9, %tx;
            RP:
            setp.ge.u32 %p7, %r9, %s_half;
            @%p7 bra RP_END;
            shl.b32 %r10, %r9, 1;
            add.u32 %r11, %r9, %s_half;
            add.u32 %r12, %r10, 1;
            selp.b32 %r13, %r10, %r9, %p6;
            selp.b32 %r14, %r12, %r11, %p6;
            mul.wide.u32 %rd5, %r13, 4;
            mul.wide.u32 %rd6, %r14, 4;
            add.u64 %rd7, %rd5, %rd2;
            ld.global.f32 %f2, [%rd7];
            add.u64 %rd7, %rd6, %rd2;
            ld.global.f32 %f3, [%rd7];
            {GainLoad("%rd5", "%f5")}
            add.f32 %f5, %f5, %s_offset;
            {GainLoad("%rd6", "%f6")}
            add.f32 %f6, %f6, %s_offset;
            mul.f32 %f2, %f2, %f1;
            mul.f32 %f2, %f2, %f5;
            mul.f32 %f3, %f3, %f1;
            mul.f32 %f3, %f3, %f6;
            add.u32 %r15, %r8, %r9;
            mul.wide.u32 %rd8, %r15, 4;
            add.u64 %rd9, %rd8, %b_cos;
            ld.global.f32 %f7, [%rd9];
            add.u64 %rd9, %rd8, %b_sin;
            ld.global.f32 %f8, [%rd9];
            mul.f32 %f9, %f3, %f8;
            neg.f32 %f9, %f9;
            fma.rn.f32 %f11, %f2, %f7, %f9;
            mul.f32 %f12, %f2, %f8;
            fma.rn.f32 %f13, %f3, %f7, %f12;
            add.u64 %rd7, %rd5, %rd3;
            st.global.f32 [%rd7], %f11;
            add.u64 %rd7, %rd6, %rd3;
            st.global.f32 [%rd7], %f13;
            add.u32 %r9, %r9, %nt;
            bra RP;
            RP_END:
            shl.b32 %r9, %s_half, 1;
            add.u32 %r9, %r9, %tx;
            PT:
            setp.ge.u32 %p7, %r9, %s_cols;
            @%p7 bra PT_END;
            mul.wide.u32 %rd5, %r9, 4;
            add.u64 %rd7, %rd5, %rd2;
            ld.global.f32 %f2, [%rd7];
            {GainLoad("%rd5", "%f5")}
            add.f32 %f5, %f5, %s_offset;
            mul.f32 %f2, %f2, %f1;
            mul.f32 %f2, %f2, %f5;
            add.u64 %rd7, %rd5, %rd3;
            st.global.f32 [%rd7], %f2;
            add.u32 %r9, %r9, %nt;
            bra PT;
            PT_END:
            """);

        // The same for two tensors in one launch (the query and key heads): rows past rows1 belong to x2 (gain2, y2, heads2).
        Block("rms_norm_rope2_f32", ["x", "gain", "cos", "sin", "positions", "y", "x2", "gain2", "y2"],
            [("u32", "cols"), ("f32", "eps"), ("f32", "offset"), ("u32", "heads"), ("u32", "steps"), ("u32", "half"), ("u32", "interleaved"),
                ("u32", "rows1"), ("f32", "eps2"), ("f32", "offset2"), ("u32", "heads2")],
            """
            setp.ge.u32 %p15, %row, %s_rows1;
            @%p15 sub.u32 %row, %row, %s_rows1;
            @%p15 mov.u64 %b_x, %b_x2;
            @%p15 mov.u64 %b_gain, %b_gain2;
            @%p15 mov.u64 %b_y, %b_y2;
            @%p15 mov.u32 %s_heads, %s_heads2;
            @%p15 mov.f32 %s_eps, %s_eps2;
            @%p15 mov.f32 %s_offset, %s_offset2;
            """ + rowStart + $"""
            add.u64 %rd2, %b_x, %rd1;
            add.u64 %rd3, %b_y, %rd1;
            cvt.rn.f32.u32 %f10, %s_cols;
            mov.f32 %f1, {Zero};
            """ + "\n" + StridedLoop("RS", "%rd2", "%s_cols", "fma.rn.f32 %f1, %f2, %f2, %f1;") + "\n"
            + BlockReduce("RSUM", "%f1", "add", Zero) + "\n" + $"""
            div.rn.f32 %f1, %f1, %f10;
            add.f32 %f1, %f1, %s_eps;
            sqrt.rn.f32 %f1, %f1;
            rcp.rn.f32 %f1, %f1;
            div.u32 %r7, %row, %s_heads;
            rem.u32 %r7, %r7, %s_steps;
            mul.wide.u32 %rd4, %r7, 4;
            add.u64 %rd4, %rd4, %b_positions;
            ld.global.f32 %f4, [%rd4];
            cvt.rzi.u32.f32 %r8, %f4;
            mul.lo.u32 %r8, %r8, %s_half;
            setp.ne.u32 %p6, %s_interleaved, 0;
            mov.u32 %r9, %tx;
            RP:
            setp.ge.u32 %p7, %r9, %s_half;
            @%p7 bra RP_END;
            shl.b32 %r10, %r9, 1;
            add.u32 %r11, %r9, %s_half;
            add.u32 %r12, %r10, 1;
            selp.b32 %r13, %r10, %r9, %p6;
            selp.b32 %r14, %r12, %r11, %p6;
            mul.wide.u32 %rd5, %r13, 4;
            mul.wide.u32 %rd6, %r14, 4;
            add.u64 %rd7, %rd5, %rd2;
            ld.global.f32 %f2, [%rd7];
            add.u64 %rd7, %rd6, %rd2;
            ld.global.f32 %f3, [%rd7];
            {GainLoad("%rd5", "%f5")}
            add.f32 %f5, %f5, %s_offset;
            {GainLoad("%rd6", "%f6")}
            add.f32 %f6, %f6, %s_offset;
            mul.f32 %f2, %f2, %f1;
            mul.f32 %f2, %f2, %f5;
            mul.f32 %f3, %f3, %f1;
            mul.f32 %f3, %f3, %f6;
            add.u32 %r15, %r8, %r9;
            mul.wide.u32 %rd8, %r15, 4;
            add.u64 %rd9, %rd8, %b_cos;
            ld.global.f32 %f7, [%rd9];
            add.u64 %rd9, %rd8, %b_sin;
            ld.global.f32 %f8, [%rd9];
            mul.f32 %f9, %f3, %f8;
            neg.f32 %f9, %f9;
            fma.rn.f32 %f11, %f2, %f7, %f9;
            mul.f32 %f12, %f2, %f8;
            fma.rn.f32 %f13, %f3, %f7, %f12;
            add.u64 %rd7, %rd5, %rd3;
            st.global.f32 [%rd7], %f11;
            add.u64 %rd7, %rd6, %rd3;
            st.global.f32 [%rd7], %f13;
            add.u32 %r9, %r9, %nt;
            bra RP;
            RP_END:
            shl.b32 %r9, %s_half, 1;
            add.u32 %r9, %r9, %tx;
            PT:
            setp.ge.u32 %p7, %r9, %s_cols;
            @%p7 bra PT_END;
            mul.wide.u32 %rd5, %r9, 4;
            add.u64 %rd7, %rd5, %rd2;
            ld.global.f32 %f2, [%rd7];
            {GainLoad("%rd5", "%f5")}
            add.f32 %f5, %f5, %s_offset;
            mul.f32 %f2, %f2, %f1;
            mul.f32 %f2, %f2, %f5;
            add.u64 %rd7, %rd5, %rd3;
            st.global.f32 [%rd7], %f2;
            add.u32 %r9, %r9, %nt;
            bra PT;
            PT_END:
            """);

        // Queries, keys and values [batch, steps, heads·cols] (the projections) → the layouts attention reads, in one
        // launch: rows1 query rows, then rows2 key rows, then rows2 value rows (row = (b·steps + s)·heads + h). Query and
        // key heads are RMS-normalized with their gain when flags & 1, and rotated (half pairs, as rope_f32; half 0: no
        // rotation); values are copied. Queries go to y [batch, heads, steps, cols]; keys and values to y2 / y3
        // [batch, heads2, cap, stride] at row offset + s, offset = pos[0] when flags & 4 (a cache) else 0.
        // A cache of 16-bit floats (flags & 8: two values a four-byte element, the row `stride` elements) takes each key and
        // value rounded once to float16 at its place. A cache of stored rows (KeyValueLayouts.Stored, stride = cols): rows
        // of bfloat16 values (flags & 16) take each value rounded once to bfloat16 at its place (kv_write_sb's rounding);
        // rows of int8 codes after their float32 scale (flags & 32: 4 + cols bytes a row) take the row's values made twice,
        // first for their largest magnitude (reduced over the row's threads), then each rounded into its code by the row's
        // scale (kv_write_s8's rounding: KeyValueLayouts.RoundRows' bits), the scale written by thread 0. Rows of int8 codes
        // after a scale a group of 2^g values (flags bits 12 to 15: g, from 2 to 5; flags & 64: float16 scales, else
        // float32; the codes from the first word after the cols / 2^g scales, at most NormRopeGroups of them) take the same
        // two makings, each value's magnitude into its group's largest (%gm0 .. ), each group's reduced over the row's
        // threads in turn, then each code by its group's scale (rounded to float16 where they are), each group's scale
        // written by the thread of its first column.
        const string Store = """
            add.u32 %r27, %r21, {1};
            @%p16 bra {2}_H;
            @%cp0 bra {2}_B;
            mul.wide.u32 %rd11, %r27, 4;
            add.u64 %rd11, %rd11, %rd10;
            st.global.f32 [%rd11], {0};
            bra {2}_E;
            {2}_H:
            shl.b32 %r28, %r21, 1;
            add.u32 %r28, %r28, {1};
            mul.wide.u32 %rd11, %r28, 2;
            add.u64 %rd11, %rd11, %rd10;
            cvt.rn.f16.f32 %hs, {0};
            st.global.b16 [%rd11], %hs;
            bra {2}_E;
            {2}_B:
            mul.wide.u32 %rd11, %r27, 2;
            add.u64 %rd11, %rd11, %rd10;
            mov.b32 %cu0, {0};
            {3}
            st.global.u16 [%rd11], %cu1;
            {2}_E:
            """;

        // An int8 row's first making: the value's magnitude into the row's largest (%cf0).
        const string Largest = """
            abs.f32 %cf2, {0};
            max.f32 %cf0, %cf0, %cf2;
            """;

        // A grouped int8 row's first making: the value's magnitude into its group's largest (the column's group: column >>
        // %cl, one of %gm0 .. ).
        string groupLargest = "abs.f32 %cf2, {0};\nshr.b32 %cu1, {1}, %cl;\n" + string.Concat(Enumerable.Range(0, NormRopeGroups).Select(k =>
            string.Create(CultureInfo.InvariantCulture, $"setp.eq.u32 %cq0, %cu1, {k};\n@%cq0 max.f32 %gm{k}, %gm{k}, %cf2;\n")));

        // A grouped int8 row's second making: its group's scale (its largest over 127, made float16 where the scales are:
        // %cqh), written by the group's first column at %cd + group · %csb; the value's code as Code's, at %cd + %ccode +
        // column.
        string groupCode = "shr.b32 %cu1, {1}, %cl;\nmov.f32 %cf3, 0f00000000;\n" + string.Concat(Enumerable.Range(0, NormRopeGroups).Select(k =>
            string.Create(CultureInfo.InvariantCulture, $"setp.eq.u32 %cq0, %cu1, {k};\n@%cq0 mov.f32 %cf3, %gm{k};\n"))) + """
            div.rn.f32 %cf1, %cf3, 0f42FE0000;
            @%cqh cvt.rn.f16.f32 %hs, %cf1;
            @%cqh cvt.f32.f16 %cf1, %hs;
            and.b32 %cu2, {1}, %cgm;
            setp.eq.u32 %cq1, %cu2, 0;
            mul.lo.u32 %cu3, %cu1, %csb;
            cvt.u64.u32 %rd11, %cu3;
            add.u64 %rd11, %rd11, %cd;
            and.pred %cq2, %cq1, %cqh;
            @%cq2 st.global.b16 [%rd11], %hs;
            and.pred %cq2, %cq1, !%cqh;
            @%cq2 st.global.f32 [%rd11], %cf1;
            setp.eq.f32 %cp3, %cf1, 0f00000000;
            div.rn.f32 %cf2, {0}, %cf1;
            cvt.rni.s32.f32 %cu0, %cf2;
            min.s32 %cu0, %cu0, 127;
            max.s32 %cu0, %cu0, -127;
            @%cp3 mov.u32 %cu0, 0;
            add.u32 %cu3, {1}, %ccode;
            cvt.u64.u32 %rd11, %cu3;
            add.u64 %rd11, %rd11, %cd;
            st.global.u8 [%rd11], %cu0;
            """;

        // An int8 row's second making: the value's code, the nearest of value / scale (%cf1), a tie to even, within ±127
        // (a row of zeros, %cp3: 0), after the row's scale at %cd.
        const string Code = """
            div.rn.f32 %cf2, {0}, %cf1;
            cvt.rni.s32.f32 %cu0, %cf2;
            min.s32 %cu0, %cu0, 127;
            max.s32 %cu0, %cu0, -127;
            @%cp3 mov.u32 %cu0, 0;
            cvt.u64.u32 %rd11, {1};
            add.u64 %rd11, %rd11, %cd;
            st.global.u8 [%rd11+4], %cu0;
            """;
        string brainRound = BrainRound("%cu0", "%cu1", "%cu2", "%cu3", "%cp2");
        string[] normRopePointers = ["x", "gain", "x2", "gain2", "x3", "cos", "sin", "positions", "pos", "y", "y2", "y3"];
        (string Type, string Name)[] normRopeScalars = [("u32", "cols"), ("f32", "eps"), ("f32", "offset"), ("u32", "heads"), ("f32", "eps2"), ("f32", "offset2"), ("u32", "heads2"),
                ("u32", "steps"), ("u32", "half"), ("u32", "interleaved"), ("u32", "rows1"), ("u32", "rows2"), ("u32", "flags"), ("u32", "cap"),
                ("u32", "stride")];
        string NormRopeRegisters = "    .reg .b16 %hs;\n    .reg .f32 %cf<4>;\n    .reg .b32 %cu<4>;\n    .reg .pred %cp<4>;\n    .reg .b64 %cd;\n"
            + string.Create(CultureInfo.InvariantCulture, $"    .reg .f32 %gm<{NormRopeGroups}>;\n    .reg .b32 %cl, %cn, %cgm, %csb, %ccode, %cg;\n    .reg .pred %cq<3>, %cqh, %cqg;");

        // The row's values made (rotated pairs, then the rest), each handed to `store` (its value's register, its column's
        // register, a label of its own): labels tagged `tag`, so a row may be made more than once.
        string NormRopeValues(string tag, Func<string, string, string, string> store) =>
            $"""
                setp.eq.u32 %p10, %r23, 0;
                @%p10 bra RP{tag}_END;
                mul.wide.u32 %rd4, %r18, 4;
                add.u64 %rd4, %rd4, %b_positions;
                ld.global.f32 %f4, [%rd4];
                cvt.rzi.u32.f32 %r8, %f4;
                mul.lo.u32 %r8, %r8, %s_half;
                setp.ne.u32 %p6, %s_interleaved, 0;
                mov.u32 %r9, %tx;
                RP{tag}:
                setp.ge.u32 %p7, %r9, %r23;
                @%p7 bra RP{tag}_END;
                shl.b32 %r10, %r9, 1;
                add.u32 %r11, %r9, %r23;
                add.u32 %r12, %r10, 1;
                selp.b32 %r13, %r10, %r9, %p6;
                selp.b32 %r14, %r12, %r11, %p6;
                mul.wide.u32 %rd5, %r13, 4;
                mul.wide.u32 %rd6, %r14, 4;
                add.u64 %rd7, %rd5, %rd2;
                ld.global.f32 %f2, [%rd7];
                add.u64 %rd7, %rd6, %rd2;
                ld.global.f32 %f3, [%rd7];
                mov.f32 %f5, 0f3F800000;
                mov.f32 %f6, 0f3F800000;
                {GainLoad("%rd5", "%f5", "@%p11 ")}
                @%p11 add.f32 %f5, %f5, %s_offset;
                {GainLoad("%rd6", "%f6", "@%p11 ")}
                @%p11 add.f32 %f6, %f6, %s_offset;
                mul.f32 %f2, %f2, %f1;
                mul.f32 %f2, %f2, %f5;
                mul.f32 %f3, %f3, %f1;
                mul.f32 %f3, %f3, %f6;
                add.u32 %r15, %r8, %r9;
                mul.wide.u32 %rd8, %r15, 4;
                add.u64 %rd9, %rd8, %b_cos;
                ld.global.f32 %f7, [%rd9];
                add.u64 %rd9, %rd8, %b_sin;
                ld.global.f32 %f8, [%rd9];
                mul.f32 %f9, %f3, %f8;
                neg.f32 %f9, %f9;
                fma.rn.f32 %f11, %f2, %f7, %f9;
                mul.f32 %f12, %f2, %f8;
                fma.rn.f32 %f13, %f3, %f7, %f12;
                """ + "\n" + store("%f11", "%r13", $"SA{tag}") + "\n" + store("%f13", "%r14", $"SB{tag}") + "\n" + $"""
                add.u32 %r9, %r9, %nt;
                bra RP{tag};
                RP{tag}_END:
                shl.b32 %r9, %r23, 1;
                add.u32 %r9, %r9, %tx;
                PT{tag}:
                setp.ge.u32 %p7, %r9, %s_cols;
                @%p7 bra PT{tag}_END;
                mul.wide.u32 %rd5, %r9, 4;
                add.u64 %rd7, %rd5, %rd2;
                ld.global.f32 %f2, [%rd7];
                mov.f32 %f5, 0f3F800000;
                {GainLoad("%rd5", "%f5", "@%p11 ")}
                @%p11 add.f32 %f5, %f5, %s_offset;
                mul.f32 %f2, %f2, %f1;
                mul.f32 %f2, %f2, %f5;
                """ + "\n" + store("%f2", "%r9", $"SC{tag}") + "\n" + $"""
                add.u32 %r9, %r9, %nt;
                bra PT{tag};
                PT{tag}_END:
                """;

        // reduce(label, register, op): the row's threads' reduction of the register (a block a row, or a warp a row).
        string NormRopeBody(Func<string, string, string, string> reduce) =>
            $"""
                mov.u32 %r20, 0;
                mov.u64 %rd10, %b_y;
                mov.u32 %r24, %s_steps;
                mov.u32 %r25, 0;
                mov.u32 %r26, %s_cols;
                setp.ge.u32 %p15, %row, %s_rows1;
                @%p15 sub.u32 %row, %row, %s_rows1;
                @%p15 mov.u64 %b_x, %b_x2;
                @%p15 mov.u64 %b_gain, %b_gain2;
                @%p15 mov.u32 %s_heads, %s_heads2;
                @%p15 mov.f32 %s_eps, %s_eps2;
                @%p15 mov.f32 %s_offset, %s_offset2;
                @%p15 mov.u32 %r20, 1;
                @%p15 mov.u64 %rd10, %b_y2;
                @%p15 mov.u32 %r24, %s_cap;
                @%p15 mov.u32 %r26, %s_stride;
                setp.ge.and.u32 %p14, %row, %s_rows2, %p15;
                @%p14 sub.u32 %row, %row, %s_rows2;
                @%p14 mov.u64 %b_x, %b_x3;
                @%p14 mov.u32 %r20, 2;
                @%p14 mov.u64 %rd10, %b_y3;
                and.b32 %r16, %s_flags, 4;
                setp.ne.and.u32 %p13, %r16, 0, %p15;
                and.b32 %r16, %s_flags, 8;
                setp.ne.and.u32 %p16, %r16, 0, %p13;
                and.b32 %r16, %s_flags, 16;
                setp.ne.and.u32 %cp0, %r16, 0, %p13;
                and.b32 %r16, %s_flags, 32;
                setp.ne.and.u32 %cp1, %r16, 0, %p13;
                @%p13 ld.global.f32 %f14, [%b_pos];
                @%p13 cvt.rzi.u32.f32 %r25, %f14;
                and.b32 %r16, %s_flags, 1;
                setp.ne.u32 %p11, %r16, 0;
                setp.lt.and.u32 %p11, %r20, 2, %p11;
                selp.b32 %r23, 0, %s_half, %p14;
                rem.u32 %r16, %row, %s_heads;
                div.u32 %r17, %row, %s_heads;
                rem.u32 %r18, %r17, %s_steps;
                div.u32 %r17, %r17, %s_steps;
                mad.lo.u32 %r17, %r17, %s_heads, %r16;
                mad.lo.u32 %r17, %r17, %r24, %r25;
                add.u32 %r17, %r17, %r18;
                mul.lo.u32 %r21, %r17, %r26;
                shr.u32 %cg, %s_flags, 12;
                and.b32 %cg, %cg, 15;
                setp.ne.u32 %cqg, %cg, 0;
                and.b32 %r16, %s_flags, 64;
                setp.ne.u32 %cqh, %r16, 0;
                selp.b32 %cl, %cg, 31, %cqg;
                mov.u32 %cgm, 1;
                shl.b32 %cgm, %cgm, %cg;
                sub.u32 %cgm, %cgm, 1;
                shr.u32 %cn, %s_cols, %cg;
                selp.b32 %cn, %cn, 1, %cqg;
                selp.b32 %csb, 2, 4, %cqh;
                mul.lo.u32 %ccode, %cn, %csb;
                add.u32 %ccode, %ccode, 3;
                and.b32 %ccode, %ccode, 0xFFFFFFFC;
                add.u32 %r16, %s_cols, %ccode;
                mul.wide.u32 %cd, %r17, %r16;
                add.u64 %cd, %cd, %rd10;
                """ + rowStart + $"""
                add.u64 %rd2, %b_x, %rd1;
                mov.f32 %f1, {One};
                @!%p11 bra NORM_END;
                cvt.rn.f32.u32 %f10, %s_cols;
                mov.f32 %f1, {Zero};
                """ + "\n" + StridedLoop("RS", "%rd2", "%s_cols", "fma.rn.f32 %f1, %f2, %f2, %f1;") + "\n"
                + reduce("RSUM", "%f1", "add") + "\n" + $"""
                div.rn.f32 %f1, %f1, %f10;
                add.f32 %f1, %f1, %s_eps;
                sqrt.rn.f32 %f1, %f1;
                rcp.rn.f32 %f1, %f1;
                NORM_END:
                @%cp1 bra CODES;
                """ + "\n" + NormRopeValues("", (value, column, label) => string.Format(CultureInfo.InvariantCulture, Store, value, column, label, brainRound)) + "\n" + $"""
                bra ROW_END;
                CODES:
                @%cqg bra GCODES;
                mov.f32 %cf0, {Zero};
                """ + "\n" + NormRopeValues("L", (value, _, _) => string.Format(CultureInfo.InvariantCulture, Largest, value)) + "\n"
                + reduce("CMAX", "%cf0", "max") + "\n" + """
                div.rn.f32 %cf1, %cf0, 0f42FE0000;
                setp.eq.u32 %cp2, %tx, 0;
                @%cp2 st.global.f32 [%cd], %cf1;
                setp.eq.f32 %cp3, %cf1, 0f00000000;
                """ + "\n" + NormRopeValues("C", (value, column, _) => string.Format(CultureInfo.InvariantCulture, Code, value, column)) + "\n" + """
                bra ROW_END;
                GCODES:
                """ + string.Concat(Enumerable.Range(0, NormRopeGroups).Select(k => string.Create(CultureInfo.InvariantCulture, $"mov.f32 %gm{k}, {Zero};\n")))
                + NormRopeValues("GL", (value, column, _) => string.Format(CultureInfo.InvariantCulture, groupLargest, value, column)) + "\n"
                + string.Concat(Enumerable.Range(0, NormRopeGroups).Select(k => string.Create(CultureInfo.InvariantCulture,
                    $"setp.le.u32 %cq0, %cn, {k};\n@%cq0 bra GMAX_END;\n") + reduce(string.Create(CultureInfo.InvariantCulture, $"GMAX{k}"), string.Create(CultureInfo.InvariantCulture, $"%gm{k}"), "max") + "\n"))
                + "GMAX_END:\n"
                + NormRopeValues("GC", (value, column, _) => string.Format(CultureInfo.InvariantCulture, groupCode, value, column)) + "\n" + """
                ROW_END:
                """;
        Block("norm_rope_heads_f32", normRopePointers, normRopeScalars, NormRopeBody((label, reg, op) => BlockReduce(label, reg, op, Zero)),
            registers: NormRopeRegisters);

        // The same a warp a row (norm_rope_heads_warps_f32: the block's warps each its own head, PtxKernels.RowWarps): the
        // instructions of norm_rope_heads_f32 at 32 threads, its sum of squares by the warp's butterflies alone (what the
        // block's reduction gives for one warp, bit for bit), no barrier. A measured choice against the block a row
        // (CudaBackend.NormRopeHeadsKernel): K3 timed a warp a head faster than a block a head in a replayed step.
        Warps("norm_rope_heads_warps_f32", normRopePointers, normRopeScalars, NormRopeBody((_, reg, op) => WarpReduce(reg, op)), registers: NormRopeRegisters);
    }

    // act(gate) and act'(gate) into %f5 and %f6 (kind %s_kind: 0 SiLU, 1 GELU tanh, 2 ReLU, 3 tanh) from %f1; the up side's
    // function into %f19 (up itself, or sigmoid(up) for kind 3) and its slope into %f17 (1, or sigmoid'(up)); %f2 keeps the up
    // value as read. Uses %f1-%f12, %f17, %f19, %p5 and %p6; shared by the gated kernels and expert_gated_f32 (PtxKernels.Routing.cs).
    private static string GatedActivation => GatedActivationText("%f", "%p", "ACT");

    // GatedActivation's instructions with registers `f` (floats) and `p` (predicates) and labels `label`_…: a kernel that
    // holds the activation beside registers of its own (the float4 lane's gated writer: %af, %ap, a label a value) takes
    // them as written, not renamed.
    private static string GatedActivationText(string f, string p, string label) => $"""
            mov.f32 {f}17, {One};
            mov.f32 {f}19, {f}2;
            setp.eq.u32 {p}5, %s_kind, 1;
            @{p}5 bra {label}_GELU;
            setp.eq.u32 {p}5, %s_kind, 2;
            @{p}5 bra {label}_RELU;
            setp.eq.u32 {p}5, %s_kind, 3;
            @{p}5 bra {label}_TANH;
            mul.f32 {f}3, {f}1, {F(-1.4426950408889634f)};
            ex2.approx.ftz.f32 {f}3, {f}3;
            add.f32 {f}3, {f}3, {One};
            rcp.rn.f32 {f}3, {f}3;
            mul.f32 {f}5, {f}1, {f}3;
            sub.f32 {f}4, {One}, {f}3;
            fma.rn.f32 {f}4, {f}1, {f}4, {One};
            mul.f32 {f}6, {f}3, {f}4;
            bra {label}_DONE;
            {label}_GELU:
            mul.f32 {f}7, {f}1, {f}1;
            mul.f32 {f}8, {f}7, {f}1;
            fma.rn.f32 {f}8, {f}8, {F(0.044715f)}, {f}1;
            mul.f32 {f}8, {f}8, {F(0.7978845608f)};
            mul.f32 {f}9, {f}8, {F(2.8853900817779268f)};
            ex2.approx.ftz.f32 {f}9, {f}9;
            add.f32 {f}9, {f}9, {One};
            rcp.rn.f32 {f}9, {f}9;
            fma.rn.f32 {f}9, {f}9, {F(-2f)}, {One};
            add.f32 {f}10, {f}9, {One};
            mul.f32 {f}5, {f}10, {f}1;
            mul.f32 {f}5, {f}5, {F(0.5f)};
            mul.f32 {f}11, {f}9, {f}9;
            sub.f32 {f}11, {One}, {f}11;
            mul.f32 {f}11, {f}11, {f}1;
            mul.f32 {f}11, {f}11, {F(0.5f * 0.7978845608f)};
            fma.rn.f32 {f}12, {f}7, {F(3f * 0.044715f)}, {One};
            mul.f32 {f}11, {f}11, {f}12;
            fma.rn.f32 {f}6, {f}10, {F(0.5f)}, {f}11;
            bra {label}_DONE;
            {label}_RELU:
            max.f32 {f}5, {f}1, {Zero};
            setp.gt.f32 {p}6, {f}1, {Zero};
            selp.f32 {f}6, {One}, {Zero}, {p}6;
            bra {label}_DONE;
            {label}_TANH:
            mul.f32 {f}9, {f}1, {F(2.8853900817779268f)};
            ex2.approx.ftz.f32 {f}9, {f}9;
            add.f32 {f}9, {f}9, {One};
            rcp.rn.f32 {f}9, {f}9;
            fma.rn.f32 {f}5, {f}9, {F(-2f)}, {One};
            mul.f32 {f}6, {f}5, {f}5;
            sub.f32 {f}6, {One}, {f}6;
            mul.f32 {f}3, {f}2, {F(-1.4426950408889634f)};
            ex2.approx.ftz.f32 {f}3, {f}3;
            add.f32 {f}3, {f}3, {One};
            rcp.rn.f32 {f}19, {f}3;
            sub.f32 {f}17, {One}, {f}19;
            mul.f32 {f}17, {f}17, {f}19;
            {label}_DONE:
            """;

    /// <summary>Columns a lane of <see cref="RegisterNorm"/>'s kernels holds of a chunk (adjacent; their loads issued together).</summary>
    public const int NormValues = 4;

    /// <summary>Columns of one chunk of <see cref="RegisterNorm"/>'s sum of squares: a warp's 32 lanes of NormValues.</summary>
    public const int NormChunk = 32 * NormValues;

    /// <summary>
    /// How a gain kept as stored in a per-element type reads (<see cref="DescribedPlan.ElementRead"/>): the bytes a value
    /// takes, how its bits make a number, and the code offset added to it.
    /// </summary>
    /// <param name="Bytes">Bytes a value takes.</param>
    /// <param name="Read">How its bits make a number.</param>
    /// <param name="Offset">The code offset added to it.</param>
    /// <param name="Table">A code of at most 8 bits read through its table: the table in its narrowest exact form (a float's bits by arithmetic, int8s, else float32 words), else null.</param>
    internal readonly record struct ElementGain(int Bytes, DescribedPlan.Read Read, double Offset, DescribedPlan.HeldTable? Table = null);

    /// <summary>The module of <see cref="StoredGainNorms"/> for the type of <paramref name="description"/>: named by the description's key number.</summary>
    internal static string StoredGainNormsName(TypeDescription description) =>
        string.Create(CultureInfo.InvariantCulture, $"stored_gain_norms_{description.KeyNumber}");

    /// <summary>The RMS norms' kernels in <see cref="StoredGainNorms"/>' module, with their parameter counts, in the order made.</summary>
    internal static readonly (string Name, int Parameters)[] StoredGainNormKernels =
    [
        ("rms_norm_affine_f32", 7), ("rms_norm_affine_f32_v4", 7), ("add_rms_norm_affine_f32", 9), ("add_rms_norm_affine_f32_v4", 9),
        ("add_rms_norm_affine_quant_f32_v4", 14), ("add_rms_norm_affine_quant2_f32_v4", 14),
        ("rms_norm_rope_f32", 14), ("rms_norm_rope2_f32", 21), ("norm_rope_heads_f32", 28), ("norm_rope_heads_warps_f32", 28),
    ];

    /// <summary>
    /// The RMS norms over a gain kept as stored in a per-element type (<paramref name="read"/>): the float32 gain's kernels
    /// (the same names, parameters, blocks and sums: RegisterNorm), each gain value read from its own bytes as stored and
    /// made float32 in registers where the norm reads it, never staged; a module of its own (PTX 6.0, sm_50).
    /// </summary>
    internal static string StoredGainNorms(PtxHeader header, ElementGain read)
    {
        var sb = new StringBuilder();
        sb.AppendLine($".version {header.Version("6.0")}");
        sb.AppendLine($".target {header.Target("sm_50")}");
        sb.AppendLine(".address_size 64");
        sb.AppendLine();
        sb.AppendLine(".extern .shared .align 4 .b8 norm_chunks[];");
        StoredTable(sb, "stored_gain_table", read);

        RegisterNorm(sb, "rms_norm_affine_f32", residual: false, stored: read);
        RegisterNorm(sb, "rms_norm_affine_f32", residual: false, vector: true, stored: read);
        RegisterNorm(sb, "add_rms_norm_affine_f32", residual: true, stored: read);
        RegisterNorm(sb, "add_rms_norm_affine_f32", residual: true, vector: true, stored: read);
        RegisterNorm(sb, "add_rms_norm_affine_quant_f32", residual: true, vector: true, quant: true, stored: read);
        RegisterNorm(sb, "add_rms_norm_affine_quant2_f32", residual: true, vector: true, quant: true, digits: 2, stored: read);
        NormRopeKernels(sb, NormRowStart, read);
        return sb.ToString();
    }

    /// <summary>The gain-rows kernel's name (<see cref="GainRowsModule"/>) of a plan for rows aligned to <paramref name="align"/> bytes.</summary>
    internal static string GainRowsName(DescribedPlan p, int align, bool pairs) => DescribedModuleName(p, align, pairs) + "_gainrows";

    /// <summary>
    /// The module scaling rows by a gain kept as stored in a type of blocks (CudaBackend.BlockGainNorm): y [count, dim] =
    /// y · (gain + p_offset), each gain value read through the described lane's plan in registers as the stored lookup reads a
    /// table's row (DescribedGather), its tables the module's own; plain PTX (6.0, sm_50). Its one kernel takes 7
    /// parameters: the gain, y, the rows, the row's values, its bytes, the blocks a row and the offset.
    /// </summary>
    internal static (string Name, string Source) GainRowsModule(PtxHeader header, DescribedPlan p, int align, bool pairs)
    {
        var sb = new StringBuilder($".version {header.Version("6.0")}\n.target {header.Target("sm_50")}\n.address_size 64\n");
        int words = DescribedModuleTables(sb, p);
        DescribedGather(sb, p, align, pairs, words, gainRows: true);
        return (GainRowsName(p, align, pairs), sb.ToString());
    }

    // The registers StoredGainLoads' reads take: the loaded bits, a 16-bit half, an address, the table's address and its
    // offset; a float's bit arithmetic's two words and predicate (DescribedPlan.Held.Bits).
    private static string StoredGainRegisters(ElementGain read) => "    .reg .b32 %gsb;\n    .reg .b16 %gsh;\n    .reg .b64 %gsw, %gst, %gsx;"
        + (read.Table is { Held: DescribedPlan.Held.Bits } ? "\n    .reg .b32 %gsc, %gsd;\n    .reg .pred %gsq;" : "");

    // A row kernel's body (NormRopeKernels') with each float32 gain load (`add.u64 %rd7, <col · 4>, %b_gain;` then a
    // load of %rd7 into a float register, predicated or not) replaced by the element's read of the same column: its own
    // bytes (the column · the element's bytes past the gain) loaded and made float32 in registers as RegisterNorm's
    // StoredGain makes them, under the load's predicate (a register the predicate leaves keeps its value).
    private static string StoredGainLoad(string offset, string target, string when, ElementGain read)
    {
        var inv = CultureInfo.InvariantCulture;
        string load = read.Bytes switch
        {
            1 => read.Read == DescribedPlan.Read.Signed ? "s8" : "u8",
            2 => read.Read == DescribedPlan.Read.Signed ? "s16" : "u16",
            _ => "u32",
        };
        var s = new StringBuilder();
        s.Append(inv, $"shr.u64 %gsw, {offset}, 2;\n");
        s.Append(inv, $"mul.lo.u64 %gsw, %gsw, {read.Bytes};\n");
        s.Append("add.u64 %gsw, %gsw, %b_gain;\n");
        s.Append("mov.b32 %gsb, 0;\n");
        s.Append(inv, $"{when}ld.global.nc.{load} %gsb, [%gsw];\n");
        switch (read.Read)
        {
            case DescribedPlan.Read.Table:
                s.Append(TableElement(read.Table!, "stored_gain_table", "%gsb", target, "%gst", "%gsx", "%gsc", "%gsd", "%gsq", "%gsh", when));
                break;
            case DescribedPlan.Read.Signed:
                s.Append(inv, $"{when}cvt.rn.f32.s32 {target}, %gsb;");
                break;
            case DescribedPlan.Read.Unsigned:
                s.Append(inv, $"{when}cvt.rn.f32.u32 {target}, %gsb;");
                break;
            case DescribedPlan.Read.High:
                s.Append(inv, $"shl.b32 %gsb, %gsb, {32 - 8 * read.Bytes};\n");
                s.Append(inv, $"{when}mov.b32 {target}, %gsb;");
                break;
            case DescribedPlan.Read.Half:
                s.Append("cvt.u16.u32 %gsh, %gsb;\n");
                s.Append(inv, $"{when}cvt.f32.f16 {target}, %gsh;");
                break;
            default:
                s.Append(inv, $"{when}mov.b32 {target}, %gsb;");
                break;
        }

        if (read.Offset != 0)
        {
            s.Append(inv, $"\n{when}add.rn.f32 {target}, {target}, 0f{BitConverter.SingleToUInt32Bits((float)read.Offset):X8};");
        }

        return s.ToString();
    }

    // A row's RMS norm with gain (with `residual`, of the residual sum a + b, which it stores) holding the row in
    // registers: one block a row of any whole number of warps (the launch's: at most 32), its sum of squares in one order
    // whatever the block: the row in chunks of NormChunk columns, chunk c's lane l holding columns c · NormChunk + 4l + u
    // (u = 0 .. 3, loads issued before any is used, the gain's with them), its squares added in column order, the lanes'
    // sums by a butterfly (every lane the same bits), the chunk's sum kept in shared memory (dynamic: 4 bytes a chunk),
    // then the chunks' sums: lane l's chunks l, l + 32, ... in order, the lanes' by a butterfly. Warp w of W takes chunks
    // w, w + W, ...; scale = 1 / sqrt(squares / cols + eps), y = v · scale · (gain + offset). Where one round of the warps
    // covers the row the outputs come from the registers; else each round's values are read again (a sum this lane
    // stored). `vector` (the kernel named with "_v4"): a lane's four columns read and written as one 16-byte access (rows
    // of whole fours, every pointer 16-byte aligned: the caller's). `quant` (vector only): each output also rounded to
    // int8 as the described lane's DescribedQuant rounds x (a block of 32 values is 8 lanes' fours: the largest magnitude
    // by three butterflies, scale = most / 127, codes round(v · 127 / most) clamped to ±127, the same instructions):
    // the codes at p_q [rows, p_kp], the blocks' scales at p_s [p_kp / 32, ms], and with p_group (the lanes of a chunk:
    // 4 or 8; 0 none) the chunks' code sums at p_sums [p_kp / (4 p_group), ms], ms the rows rounded up to 4; p_kp the row's
    // values (the caller's: the codes of a row are its values). `digits` (quant): x as that many int8 digits, as
    // DescribedQuant makes them (the first round(v · 127 / most), the next the rest times 254 so rounded; digit d's codes in
    // plane d of p_q, a plane [rows, p_kp]; a chunk's sum d1 + d2 / 254 of the digits' sums). `float4` (vector only; the
    // float4 lane's module, PtxKernels.Float4.cs): the outputs also rounded to that many E2M1 digits a block of 16 as
    // DescribedFloat4Quant rounds x (Float4Digits), at p_q, p_s and p_g as it lays them out.
    // `stored` (StoredGainNorms): the gain kept as stored in a per-element type, each of a lane's values read from its own
    // bytes and made float32 in registers by its description's read (never staged), as the float32 gain's are loaded.
    private static void RegisterNorm(StringBuilder sb, string name, bool residual, bool vector = false, bool quant = false, int digits = 1, int float4 = 0,
        ElementGain? stored = null)
    {
        const int U = NormValues;
        var inv = CultureInfo.InvariantCulture;
        string[] pointers = residual ? ["a", "b", "sum", "gain", "y"] : ["x", "gain", "y"];
        sb.AppendLine(inv, $".visible .entry {name}{(vector ? "_v4" : "")}(");
        AppendParameters(sb, quant ? [.. pointers, "q", "s", "sums"] : float4 > 0 ? [.. pointers, "q", "s", "g"] : pointers,
            quant ? [("u32", "cols"), ("f32", "eps"), ("f32", "offset"), ("u32", "kp"), ("u32", "group")] : [("u32", "cols"), ("f32", "eps"), ("f32", "offset")]);
        sb.AppendLine(")");
        sb.AppendLine(EntryOpen());
        sb.AppendLine("    .reg .pred %p<8>;");
        sb.AppendLine(inv, $"    .reg .pred %q<{U}>;");
        sb.AppendLine("    .reg .b32 %r<24>;");
        sb.AppendLine(inv, $"    .reg .b32 %c<{U}>;");
        sb.AppendLine("    .reg .f32 %f<12>;");
        sb.AppendLine(inv, $"    .reg .f32 %v<{U}>;");
        sb.AppendLine(inv, $"    .reg .f32 %w<{U}>;");
        sb.AppendLine(inv, $"    .reg .f32 %g<{U}>;");
        sb.AppendLine("    .reg .b64 %rd<16>;");
        sb.AppendLine(inv, $"    .reg .b64 %o<{U}>;");
        if (stored is not null)
        {
            sb.AppendLine(inv, $"    .reg .b32 %gb<{U}>;");
            sb.AppendLine(inv, $"    .reg .b16 %gh<{U}>;");
            sb.AppendLine("    .reg .b64 %gw;");
            if (stored.Value.Table is { Held: DescribedPlan.Held.Bits })
            {
                sb.AppendLine("    .reg .b32 %gsc, %gsd;");
                sb.AppendLine("    .reg .pred %gsq;");
            }
        }

        if (quant)
        {
            sb.AppendLine("    .reg .b32 %qa<12>;");
            sb.AppendLine("    .reg .f32 %qf<8>;");
            sb.AppendLine("    .reg .b64 %qd<6>;");
            sb.AppendLine("    .reg .pred %qp<4>;");
        }

        if (float4 > 0)
        {
            sb.AppendLine("    .reg .f32 %xm, %xt;");
            sb.AppendLine("    .shared .align 4 .b8 norm_most[128];");
        }

        var b = new StringBuilder();
        b.AppendLine("mov.u32 %r1, %ctaid.x;");
        b.AppendLine("ld.param.u32 %r2, [p_n];");
        b.AppendLine("setp.ge.u32 %p0, %r1, %r2;");
        b.AppendLine("@%p0 bra DONE;");
        if (float4 > 0)
        {
            b.AppendLine(inv, $"mov.f32 %xm, {Zero};");                  // the largest magnitude of this thread's outputs
        }

        b.AppendLine("ld.param.u32 %r3, [p_cols];");
        b.AppendLine("ld.param.f32 %f9, [p_eps];");
        b.AppendLine("ld.param.f32 %f10, [p_offset];");
        b.AppendLine("mov.u32 %r4, %tid.x;");
        b.AppendLine("mov.u32 %r5, %ntid.x;");
        b.AppendLine("and.b32 %r8, %r4, 31;");                          // lane
        b.AppendLine("shr.u32 %r9, %r4, 5;");                           // warp
        b.AppendLine("shr.u32 %r12, %r5, 5;");                          // warps
        b.AppendLine(inv, $"add.u32 %r6, %r3, {NormChunk - 1};");
        b.AppendLine(inv, $"div.u32 %r6, %r6, {NormChunk};");           // chunks
        b.AppendLine("mov.u32 %r10, norm_chunks;");
        b.AppendLine("mul.wide.u32 %rd1, %r1, %r3;");
        b.AppendLine("shl.b64 %rd1, %rd1, 2;");

        // The row's pointers (rd2: x or a, rd3: b, rd4: sum, rd5: gain, not offset by the row, rd6: y).
        string[] regs = residual ? ["%rd2", "%rd3", "%rd4", "%rd5", "%rd6"] : ["%rd2", "%rd5", "%rd6"];
        for (int i = 0; i < pointers.Length; i++)
        {
            b.AppendLine(inv, $"ld.param.u64 {regs[i]}, [p_{pointers[i]}];");
            b.AppendLine(inv, $"cvta.to.global.u64 {regs[i]}, {regs[i]};");
            if (pointers[i] != "gain")
            {
                b.AppendLine(inv, $"add.u64 {regs[i]}, {regs[i]}, %rd1;");
            }
        }

        // Chunk %r7's columns of this lane: c = %r7 · NormChunk + 4 · lane + u, inside the row or not, and their offsets.
        void Columns()
        {
            b.AppendLine(inv, $"mul.lo.u32 %r11, %r7, {NormChunk};");
            b.AppendLine(inv, $"mad.lo.u32 %r11, %r8, {U}, %r11;");
            for (int u = 0; u < U; u++)
            {
                b.AppendLine(inv, $"add.u32 %c{u}, %r11, {u};");
                b.AppendLine(inv, $"setp.lt.u32 %q{u}, %c{u}, %r3;");
                b.AppendLine(inv, $"mul.wide.u32 %o{u}, %c{u}, 4;");
            }
        }

        // The chunk's values (v: x, or a and b; again: the sums stored) and gains, 0 past the row.
        void Load(bool again)
        {
            if (vector)
            {
                for (int u = 0; u < U; u++)
                {
                    b.AppendLine(inv, $"mov.f32 %v{u}, {Zero};");
                    b.AppendLine(inv, $"mov.f32 %w{u}, {Zero};");
                    b.AppendLine(inv, $"mov.f32 %g{u}, {Zero};");
                }

                b.AppendLine(inv, $"add.u64 %rd8, {(residual && again ? "%rd4" : "%rd2")}, %o0;");
                b.AppendLine("@%q0 ld.global.v4.f32 {%v0, %v1, %v2, %v3}, [%rd8];");
                if (residual && !again)
                {
                    b.AppendLine("add.u64 %rd8, %rd3, %o0;");
                    b.AppendLine("@%q0 ld.global.v4.f32 {%w0, %w1, %w2, %w3}, [%rd8];");
                }

                if (stored is { } element)
                {
                    for (int u = 0; u < U; u++)
                    {
                        StoredGain(element, u);
                    }

                    return;
                }

                b.AppendLine("add.u64 %rd8, %rd5, %o0;");
                b.AppendLine("@%q0 ld.global.nc.v4.f32 {%g0, %g1, %g2, %g3}, [%rd8];");
                return;
            }

            for (int u = 0; u < U; u++)
            {
                b.AppendLine(inv, $"mov.f32 %v{u}, {Zero};");
                b.AppendLine(inv, $"mov.f32 %w{u}, {Zero};");
                b.AppendLine(inv, $"mov.f32 %g{u}, {Zero};");
                b.AppendLine(inv, $"add.u64 %rd8, {(residual && again ? "%rd4" : "%rd2")}, %o{u};");
                b.AppendLine(inv, $"@%q{u} ld.global.f32 %v{u}, [%rd8];");
                if (residual && !again)
                {
                    b.AppendLine(inv, $"add.u64 %rd8, %rd3, %o{u};");
                    b.AppendLine(inv, $"@%q{u} ld.global.f32 %w{u}, [%rd8];");
                }

                if (stored is { } element)
                {
                    StoredGain(element, u);
                    continue;
                }

                b.AppendLine(inv, $"add.u64 %rd8, %rd5, %o{u};");
                b.AppendLine(inv, $"@%q{u} ld.global.nc.f32 %g{u}, [%rd8];");
            }
        }

        // Gain value u of the chunk (column %c{u}) from its own bytes as stored, made float32 in registers by the element's
        // read: the bits loaded (sign-extended for a signed integer), as an integer's number, float32's, bfloat16's (float32's
        // high half) or float16's, its code offset added; 0 bits past the row.
        void StoredGain(ElementGain element, int u)
        {
            string load = element.Bytes switch
            {
                1 => element.Read == DescribedPlan.Read.Signed ? "s8" : "u8",
                2 => element.Read == DescribedPlan.Read.Signed ? "s16" : "u16",
                _ => "u32",
            };
            b.AppendLine(inv, $"mov.b32 %gb{u}, 0;");
            b.AppendLine(inv, $"mul.wide.u32 %gw, %c{u}, {element.Bytes};");
            b.AppendLine("add.u64 %gw, %rd5, %gw;");
            b.AppendLine(inv, $"@%q{u} ld.global.nc.{load} %gb{u}, [%gw];");
            switch (element.Read)
            {
                case DescribedPlan.Read.Table:
                    b.AppendLine(TableElement(element.Table!, "stored_gain_table", $"%gb{u}", $"%g{u}", "%gw", "%rd15", "%gsc", "%gsd", "%gsq", $"%gh{u}"));
                    break;
                case DescribedPlan.Read.Signed:
                    b.AppendLine(inv, $"cvt.rn.f32.s32 %g{u}, %gb{u};");
                    break;
                case DescribedPlan.Read.Unsigned:
                    b.AppendLine(inv, $"cvt.rn.f32.u32 %g{u}, %gb{u};");
                    break;
                case DescribedPlan.Read.High:
                    b.AppendLine(inv, $"shl.b32 %gb{u}, %gb{u}, {32 - 8 * element.Bytes};");
                    b.AppendLine(inv, $"mov.b32 %g{u}, %gb{u};");
                    break;
                case DescribedPlan.Read.Half:
                    b.AppendLine(inv, $"cvt.u16.u32 %gh{u}, %gb{u};");
                    b.AppendLine(inv, $"cvt.f32.f16 %g{u}, %gh{u};");
                    break;
                default:
                    b.AppendLine(inv, $"mov.b32 %g{u}, %gb{u};");
                    break;
            }

            if (element.Offset != 0)
            {
                b.AppendLine(inv, $"add.rn.f32 %g{u}, %g{u}, 0f{BitConverter.SingleToUInt32Bits((float)element.Offset):X8};");
            }
        }

        // y = v · scale · (gain + offset) of the chunk's columns.
        void Store()
        {
            for (int u = 0; u < U; u++)
            {
                b.AppendLine(inv, $"add.f32 %g{u}, %g{u}, %f10;");
                b.AppendLine(inv, $"mul.f32 %v{u}, %v{u}, %f1;");
                b.AppendLine(inv, $"mul.f32 %v{u}, %v{u}, %g{u};");
                if (!vector)
                {
                    b.AppendLine(inv, $"add.u64 %rd8, %rd6, %o{u};");
                    b.AppendLine(inv, $"@%q{u} st.global.f32 [%rd8], %v{u};");
                }
            }

            if (vector)
            {
                b.AppendLine("add.u64 %rd8, %rd6, %o0;");
                b.AppendLine("@%q0 st.global.v4.f32 [%rd8], {%v0, %v1, %v2, %v3};");
            }

            if (quant)
            {
                Rounding();
            }

            if (float4 > 0)
            {
                for (int u = 0; u < U; u++)
                {
                    b.AppendLine(inv, $"abs.f32 %xt, %v{u};");
                    b.AppendLine("max.f32 %xm, %xm, %xt;");
                }
            }
        }

        // The chunk's outputs rounded to int8 (`quant`): every lane of the warp here (lanes past the row hold zeros).
        int roundings = 0;
        void Rounding()
        {
            string done = $"ROUNDED{roundings++}";
            b.AppendLine("abs.f32 %qf0, %v0;");
            for (int u = 1; u < U; u++)
            {
                b.AppendLine(inv, $"abs.f32 %qf1, %v{u};");
                b.AppendLine("max.f32 %qf0, %qf0, %qf1;");
            }

            foreach (int lanes in new[] { 1, 2, 4 })
            {
                b.AppendLine(inv, $"shfl.sync.bfly.b32 %qf1, %qf0, {lanes}, 31, -1;");
                b.AppendLine("max.f32 %qf0, %qf0, %qf1;");
            }

            b.AppendLine("div.rn.f32 %qf2, %qf0, 0f42FE0000;");
            b.AppendLine("div.rn.f32 %qf3, 0f42FE0000, %qf0;");
            b.AppendLine("setp.eq.f32 %qp0, %qf0, 0f00000000;");
            b.AppendLine("@%qp0 mov.f32 %qf3, 0f00000000;");
            // Digit 1's codes and sum in %qa0, %qa1; digit 2's (digits 2) in %qa10, %qa11.
            b.AppendLine("mov.b32 %qa0, 0;");
            b.AppendLine("mov.b32 %qa1, 0;");
            b.AppendLine("mov.b32 %qa10, 0;");
            b.AppendLine("mov.b32 %qa11, 0;");
            for (int u = 0; u < U; u++)
            {
                b.AppendLine(inv, $"mul.rn.f32 %qf4, %v{u}, %qf3;");
                b.AppendLine("cvt.rni.s32.f32 %qa2, %qf4;");
                b.AppendLine("max.s32 %qa2, %qa2, -127;");
                b.AppendLine("min.s32 %qa2, %qa2, 127;");
                b.AppendLine(inv, $"bfi.b32 %qa0, %qa2, %qa0, {8 * u}, 8;");
                b.AppendLine("add.s32 %qa1, %qa1, %qa2;");
                if (digits > 1)
                {
                    b.AppendLine("cvt.rn.f32.s32 %qf6, %qa2;");
                    b.AppendLine("sub.rn.f32 %qf6, %qf4, %qf6;");
                    b.AppendLine("mul.rn.f32 %qf6, %qf6, 0f437E0000;");
                    b.AppendLine("cvt.rni.s32.f32 %qa2, %qf6;");
                    b.AppendLine("max.s32 %qa2, %qa2, -127;");
                    b.AppendLine("min.s32 %qa2, %qa2, 127;");
                    b.AppendLine(inv, $"bfi.b32 %qa10, %qa2, %qa10, {8 * u}, 8;");
                    b.AppendLine("add.s32 %qa11, %qa11, %qa2;");
                }
            }

            // The chunks' sums by butterflies while the warp is whole (p_group is the launch's: uniform).
            b.AppendLine("ld.param.u32 %qa3, [p_group];");
            foreach (int lanes in new[] { 1, 2, 4 })
            {
                b.AppendLine(inv, $"setp.gt.u32 %qp1, %qa3, {lanes};");
                b.AppendLine(inv, $"@!%qp1 bra {done}_S{lanes};");
                b.AppendLine(inv, $"shfl.sync.bfly.b32 %qa4, %qa1, {lanes}, 31, -1;");
                b.AppendLine("add.s32 %qa1, %qa1, %qa4;");
                if (digits > 1)
                {
                    b.AppendLine(inv, $"shfl.sync.bfly.b32 %qa4, %qa11, {lanes}, 31, -1;");
                    b.AppendLine("add.s32 %qa11, %qa11, %qa4;");
                }

                b.AppendLine(inv, $"{done}_S{lanes}:");
            }

            b.AppendLine(inv, $"@!%q0 bra {done};");
            b.AppendLine("ld.param.u64 %qd0, [p_q];");
            b.AppendLine("cvta.to.global.u64 %qd0, %qd0;");
            b.AppendLine("ld.param.u32 %qa5, [p_kp];");
            b.AppendLine("mul.wide.u32 %qd1, %r1, %qa5;");
            b.AppendLine("cvt.u64.u32 %qd2, %c0;");
            b.AppendLine("add.u64 %qd1, %qd1, %qd2;");
            b.AppendLine("add.u64 %qd1, %qd1, %qd0;");
            b.AppendLine("st.global.b32 [%qd1], %qa0;");
            if (digits > 1)
            {
                // Digit 2's plane after digit 1's: rows (p_n) · p_kp codes on.
                b.AppendLine("mul.wide.u32 %qd5, %r2, %qa5;");
                b.AppendLine("add.u64 %qd5, %qd5, %qd1;");
                b.AppendLine("st.global.b32 [%qd5], %qa10;");
            }
            // ms: the rows (p_n, %r2) rounded up to 4; the block's scale by its first lane at [c / 32, row].
            b.AppendLine("add.u32 %qa6, %r2, 3;");
            b.AppendLine("and.b32 %qa6, %qa6, -4;");
            b.AppendLine("and.b32 %qa7, %c0, 31;");
            b.AppendLine("setp.eq.u32 %qp2, %qa7, 0;");
            b.AppendLine("shr.u32 %qa8, %c0, 5;");
            b.AppendLine("mad.lo.u32 %qa8, %qa8, %qa6, %r1;");
            b.AppendLine("ld.param.u64 %qd3, [p_s];");
            b.AppendLine("cvta.to.global.u64 %qd3, %qd3;");
            b.AppendLine("mul.wide.u32 %qd4, %qa8, 4;");
            b.AppendLine("add.u64 %qd4, %qd4, %qd3;");
            b.AppendLine("@%qp2 st.global.f32 [%qd4], %qf2;");
            // The chunk's sum by its first lane at [c / (4 · group), row].
            b.AppendLine("setp.eq.u32 %qp1, %qa3, 0;");
            b.AppendLine(inv, $"@%qp1 bra {done};");
            b.AppendLine("shl.b32 %qa9, %qa3, 2;");
            b.AppendLine("rem.u32 %qa7, %c0, %qa9;");
            b.AppendLine("setp.eq.u32 %qp2, %qa7, 0;");
            b.AppendLine("div.u32 %qa8, %c0, %qa9;");
            b.AppendLine("mad.lo.u32 %qa8, %qa8, %qa6, %r1;");
            b.AppendLine("ld.param.u64 %qd3, [p_sums];");
            b.AppendLine("cvta.to.global.u64 %qd3, %qd3;");
            b.AppendLine("mul.wide.u32 %qd4, %qa8, 4;");
            b.AppendLine("add.u64 %qd4, %qd4, %qd3;");
            b.AppendLine("cvt.rn.f32.s32 %qf5, %qa1;");
            if (digits > 1)
            {
                // d1 + d2 / 254, as DescribedQuant joins them.
                b.AppendLine("cvt.rn.f32.s32 %qf7, %qa11;");
                b.AppendLine("div.rn.f32 %qf7, %qf7, 0f437E0000;");
                b.AppendLine("add.rn.f32 %qf5, %qf5, %qf7;");
            }

            b.AppendLine("@%qp2 st.global.f32 [%qd4], %qf5;");
            b.AppendLine(inv, $"{done}:");
        }

        // Each chunk of this warp: its values, the residual sums stored, its squares into shared memory.
        b.AppendLine("mov.u32 %r7, %r9;");
        b.AppendLine("SQUARES:");
        b.AppendLine("setp.ge.u32 %p1, %r7, %r6;");
        b.AppendLine("@%p1 bra SQUARES_END;");
        Columns();
        Load(again: false);
        b.AppendLine(inv, $"mov.f32 %f1, {Zero};");
        for (int u = 0; u < U; u++)
        {
            if (residual)
            {
                b.AppendLine(inv, $"add.f32 %v{u}, %v{u}, %w{u};");
                if (!vector)
                {
                    b.AppendLine(inv, $"add.u64 %rd8, %rd4, %o{u};");
                    b.AppendLine(inv, $"@%q{u} st.global.f32 [%rd8], %v{u};");
                }
            }

            b.AppendLine(inv, $"fma.rn.f32 %f1, %v{u}, %v{u}, %f1;");
        }

        if (residual && vector)
        {
            b.AppendLine("add.u64 %rd8, %rd4, %o0;");
            b.AppendLine("@%q0 st.global.v4.f32 [%rd8], {%v0, %v1, %v2, %v3};");
        }

        foreach (int offset in new[] { 16, 8, 4, 2, 1 })
        {
            b.AppendLine(inv, $"shfl.sync.bfly.b32 %f2, %f1, {offset}, 31, 0xffffffff;");
            b.AppendLine("add.f32 %f1, %f1, %f2;");
        }

        b.AppendLine("setp.eq.u32 %p2, %r8, 0;");
        b.AppendLine("shl.b32 %r13, %r7, 2;");
        b.AppendLine("add.u32 %r13, %r13, %r10;");
        b.AppendLine("@%p2 st.shared.f32 [%r13], %f1;");
        b.AppendLine("add.u32 %r7, %r7, %r12;");
        b.AppendLine("bra SQUARES;");
        b.AppendLine("SQUARES_END:");
        b.AppendLine("bar.sync 0;");

        // The chunks' sums (every warp alike): lane l adds chunks l, l + 32, ... in order, then the lanes' by a butterfly.
        b.AppendLine(inv, $"mov.f32 %f1, {Zero};");
        b.AppendLine("mov.u32 %r13, %r8;");
        b.AppendLine("shl.b32 %r14, %r8, 2;");
        b.AppendLine("add.u32 %r14, %r14, %r10;");
        b.AppendLine("CHUNKS:");
        b.AppendLine("setp.ge.u32 %p3, %r13, %r6;");
        b.AppendLine("@%p3 bra CHUNKS_END;");
        b.AppendLine("ld.shared.f32 %f2, [%r14];");
        b.AppendLine("add.f32 %f1, %f1, %f2;");
        b.AppendLine("add.u32 %r13, %r13, 32;");
        b.AppendLine("add.u32 %r14, %r14, 128;");
        b.AppendLine("bra CHUNKS;");
        b.AppendLine("CHUNKS_END:");
        foreach (int offset in new[] { 16, 8, 4, 2, 1 })
        {
            b.AppendLine(inv, $"shfl.sync.bfly.b32 %f2, %f1, {offset}, 31, 0xffffffff;");
            b.AppendLine("add.f32 %f1, %f1, %f2;");
        }

        b.AppendLine("cvt.rn.f32.u32 %f3, %r3;");
        b.AppendLine("div.rn.f32 %f1, %f1, %f3;");
        b.AppendLine("add.f32 %f1, %f1, %f9;");
        b.AppendLine("sqrt.rn.f32 %f1, %f1;");
        b.AppendLine("rcp.rn.f32 %f1, %f1;");

        // One round (every chunk a warp's first): the values and gains are the registers' (its chunk's columns again).
        string end = float4 > 0 ? "F4_MOST" : "DONE";
        b.AppendLine("setp.gt.u32 %p4, %r6, %r12;");
        b.AppendLine("@%p4 bra AGAIN;");
        b.AppendLine("setp.ge.u32 %p5, %r9, %r6;");
        b.AppendLine(inv, $"@%p5 bra {end};");
        b.AppendLine("mov.u32 %r7, %r9;");
        Columns();
        Store();
        b.AppendLine(inv, $"bra {end};");
        b.AppendLine("AGAIN:");
        b.AppendLine("mov.u32 %r7, %r9;");
        b.AppendLine("ROUND:");
        b.AppendLine("setp.ge.u32 %p5, %r7, %r6;");
        b.AppendLine(inv, $"@%p5 bra {end};");
        Columns();
        Load(again: true);
        Store();
        b.AppendLine("add.u32 %r7, %r7, %r12;");
        b.AppendLine("bra ROUND;");
        if (float4 > 0)
        {
            var e = new DescribedEmit("x");
            NormFloat4(b, e, float4, Columns);
            sb.Append(e.Declarations());
        }

        AppendBody(sb, b.ToString());
        sb.AppendLine("DONE:");
        sb.AppendLine("    ret;");
        sb.AppendLine("}");
        sb.AppendLine();
    }
}

// The per-element read of a description, for operations that read a stored operand a value at a time (a norm's gain).
internal sealed partial class DescribedPlan
{
    /// <summary>
    /// The read of a type whose blocks are one value of 1, 2 or 4 bytes, its code the whole value as one plane of bits,
    /// with no scale or minimum: the bytes, how the bits make a number (an integer of at most 24 bits, or float32's,
    /// bfloat16's or float16's bits, or a code of at most 8 bits through its numbers, these with no code offset, an
    /// integer's a whole one: exact in float32 as the type's own read gives them) and the code offset; null for any other
    /// description (read otherwise), from the description alone.
    /// </summary>
    internal static PtxKernels.ElementGain? ElementRead(TypeDescription d)
    {
        if (d is not { Values: 1, Bytes: 1 or 2 or 4, Group: 1 } || d.Planes.Count != 1 || d.Planes[0] is not { Offset: 0, Radix: 0, Places: null } plane
            || plane.Bits != 8 * d.Bytes || d.Scales is { Count: > 0 } || d.Mins is { Count: > 0 } || d.Code.Width != 1 || d.Code.Bits != 8 * d.Bytes
            || ReadOf(d.Code, out var numbers) is not { } read)
        {
            return null;
        }

        if (read == Read.Table)
        {
            // A code of at most 8 bits through its numbers, each exact in float32 (an 8-bit float's), no code offset: the
            // table in its narrowest exact form.
            bool exact = d.Code.Bits <= 8 && d.CodeOffset == 0 && numbers is not null && numbers.All(v => (double)(float)v == v || double.IsNaN(v));
            return exact && HeldTable.Of(d.Code, numbers!) is { Held: Held.Floats or Held.Bytes or Held.Bits or Held.Halves or Held.Shorts } held ? new PtxKernels.ElementGain(d.Bytes, read, 0, held) : null;
        }

        bool wholeOffset = d.CodeOffset == Math.Round(d.CodeOffset) && Math.Abs(d.CodeOffset) < 1 << 23;     // n + offset exact in float32
        return read is Read.Signed or Read.Unsigned && wholeOffset || read is Read.High or Read.Half or Read.Float32 && d.CodeOffset == 0
            ? new PtxKernels.ElementGain(d.Bytes, read, d.CodeOffset) : null;
    }
}
