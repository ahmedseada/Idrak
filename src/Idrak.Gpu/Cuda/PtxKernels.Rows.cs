// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;

namespace Idrak.Gpu.Cuda;

// PTX building blocks for kernels that give each row a block of threads (row reductions over thousands of columns,
// such as a softmax over a 150k-token vocabulary), and matrix products with few rows (token-by-token decoding).
internal static partial class PtxKernels
{
    public static readonly string[] RowNames = ["gemv_nn_f32", "gemv_nt_f32", "attention_decode_f32", "attention_rows_f32", "attention_decode_quant_f32", "attention_decode_quant2_f32", "gemm128_f32", "gemm64_f32", "gemv_multi_f32", "attention_flash_f32", "attention_flash4_f32", "attn_bwd_d_f32", "attn_bwd_kv_f32", "attn_bwd_q_f32", "transpose_f32", "sumsq_f32", "sum_cols_strided_f32", "multi_sumsq_f32", "sum_blocks_f32", "fold_chunks_f32", "multi_adamw_f32", SpanAttentionName, SpanBackwardKeysName, SpanBackwardQueriesName];

    /// <summary>Threads of a <c>gemm128_f32</c> / <c>gemm64_f32</c> block.</summary>
    public const int GemmThreads = 256;

    /// <summary>Threads per row in <see cref="RowBlock"/> kernels (a multiple of 32, at most 1024).</summary>
    public const int RowThreads = 256;

    /// <summary>Threads of the sampler's block (one row: a whole vocabulary per block, so more loads in flight).</summary>
    private static int SamplerThreads => Shapes.SamplerThreads;

    /// <summary>Rows at most this many take the few-row matrix product kernels.</summary>
    public const int GemvRows = 8;

    /// <summary>
    /// A kernel with one block of <see cref="RowThreads"/> threads per row (row = block index, below the last
    /// parameter n). Parameters are laid out as in <see cref="Elementwise"/>, so launches pass the same arguments.
    /// The body sees %row (also in %i), %tx (thread index), %nt (threads per block), %lane, %warp, %nwarps, %b_x buffer bases,
    /// %a_x = %b_x + 4·row, %s_x scalars; %r/%f/%rd/%p registers are free except those the macros below document.
    /// <paramref name="maxThreads"/>: the block the kernel is always launched with when it is larger than
    /// <see cref="RowThreads"/>, declared (<c>.maxntid</c>) so ptxas keeps its registers within what that block may use;
    /// <paramref name="registers"/>: more register declarations of the body's.
    /// </summary>
    private static void RowBlock(StringBuilder sb, string name, string[] pointers, (string Type, string Name)[] scalars, string body,
        int sharedFloats = 0, int maxThreads = 0, string? registers = null)
    {
        sb.AppendLine($".visible .entry {name}(");
        AppendParameters(sb, pointers, scalars);
        sb.AppendLine(")");
        if (maxThreads > 0)
        {
            sb.AppendLine(CultureInfo.InvariantCulture, $".maxntid {maxThreads}, 1, 1");
        }

        sb.AppendLine("{");
        sb.AppendLine("    .reg .pred %p<17>;");
        sb.AppendLine("    .reg .f32 %f<32>;");
        sb.AppendLine("    .reg .b32 %r<32>;");
        sb.AppendLine("    .reg .b64 %rd<16>;");
        sb.AppendLine("    .reg .u32 %i, %n, %row, %tx, %nt, %lane, %warp, %nwarps, %sb, %sbi, %spart;");
        sb.AppendLine("    .reg .u64 %off;");
        sb.AppendLine("    .reg .f32 %bf<4>;");
        sb.AppendLine("    .reg .b32 %br<6>;");
        sb.AppendLine("    .reg .pred %bp<4>;");
        if (registers is not null)
        {
            sb.AppendLine(registers);
        }

        sb.AppendLine(CultureInfo.InvariantCulture, $"    .shared .align 4 .b32 {name}_rv[{Shapes.MaxWarpsPerBlock}];");
        sb.AppendLine(CultureInfo.InvariantCulture, $"    .shared .align 4 .b32 {name}_ri[{Shapes.MaxWarpsPerBlock}];");
        if (sharedFloats > 0)
        {
            sb.AppendLine(CultureInfo.InvariantCulture, $"    .shared .align 4 .b32 {name}_part[{sharedFloats}];");
        }

        foreach (var p in pointers)
        {
            sb.AppendLine($"    .reg .u64 %a_{p}, %b_{p};");
        }

        foreach (var s in scalars)
        {
            sb.AppendLine($"    .reg .{s.Type} %s_{s.Name};");
        }

        sb.AppendLine($"""
                mov.u32 %row, %ctaid.x;
                ld.param.u32 %n, [p_n];
                setp.ge.u32 %p0, %row, %n;
                @%p0 bra DONE;
                mov.u32 %i, %row;
                mov.u32 %tx, %tid.x;
                mov.u32 %nt, %ntid.x;
                and.b32 %lane, %tx, 31;
                shr.u32 %warp, %tx, 5;
                add.u32 %nwarps, %nt, 31;
                shr.u32 %nwarps, %nwarps, 5;
                mov.u32 %sb, {name}_rv;
                mov.u32 %sbi, {name}_ri;
                mul.wide.u32 %off, %row, 4;
            """);
        if (sharedFloats > 0)
        {
            sb.AppendLine($"    mov.u32 %spart, {name}_part;");
        }

        foreach (var p in pointers)
        {
            sb.AppendLine($"    ld.param.u64 %b_{p}, [p_{p}];");
            sb.AppendLine($"    cvta.to.global.u64 %b_{p}, %b_{p};");
            sb.AppendLine($"    add.u64 %a_{p}, %b_{p}, %off;");
        }

        foreach (var s in scalars)
        {
            sb.AppendLine($"    ld.param.{s.Type} %s_{s.Name}, [p_{s.Name}];");
        }

        AppendBody(sb, body);
        sb.AppendLine("DONE:");
        sb.AppendLine("    ret;");
        sb.AppendLine("}");
        sb.AppendLine();
    }

    /// <summary>
    /// A kernel of one warp a row (row = block index · the block's warps + warp, below the last parameter n), its
    /// parameters as <see cref="RowBlock"/>'s: the body sees the same names, %tx its lane and %nt 32 (a row's threads), so a
    /// <see cref="RowBlock"/> body whose reductions are the warp's alone (<see cref="WarpReduce"/>: no barrier, no shared
    /// slot) runs as it does in a block of 32 threads. A warp past the rows ends at once. <paramref name="registers"/>: more
    /// register declarations of the body's (as RowBlock's).
    /// </summary>
    private static void RowWarps(StringBuilder sb, string name, string[] pointers, (string Type, string Name)[] scalars, string body, string? registers = null)
    {
        sb.AppendLine($".visible .entry {name}(");
        AppendParameters(sb, pointers, scalars);
        sb.AppendLine(")");
        sb.AppendLine("{");
        sb.AppendLine("    .reg .pred %p<17>;");
        sb.AppendLine("    .reg .f32 %f<32>;");
        sb.AppendLine("    .reg .b32 %r<32>;");
        sb.AppendLine("    .reg .b64 %rd<16>;");
        sb.AppendLine("    .reg .u32 %i, %n, %row, %tx, %nt, %lane, %warp, %nwarps;");
        sb.AppendLine("    .reg .u64 %off;");
        sb.AppendLine("    .reg .f32 %bf<4>;");
        if (registers is not null)
        {
            sb.AppendLine(registers);
        }

        foreach (var p in pointers)
        {
            sb.AppendLine($"    .reg .u64 %a_{p}, %b_{p};");
        }

        foreach (var s in scalars)
        {
            sb.AppendLine($"    .reg .{s.Type} %s_{s.Name};");
        }

        sb.AppendLine("""
                mov.u32 %tx, %tid.x;
                mov.u32 %nt, %ntid.x;
                and.b32 %lane, %tx, 31;
                shr.u32 %warp, %tx, 5;
                shr.u32 %nwarps, %nt, 5;
                mov.u32 %row, %ctaid.x;
                mad.lo.u32 %row, %row, %nwarps, %warp;
                ld.param.u32 %n, [p_n];
                setp.ge.u32 %p0, %row, %n;
                @%p0 bra DONE;
                mov.u32 %i, %row;
                mov.u32 %tx, %lane;
                mov.u32 %nt, 32;
                mov.u32 %warp, 0;
                mov.u32 %nwarps, 1;
                mul.wide.u32 %off, %row, 4;
            """);
        foreach (var p in pointers)
        {
            sb.AppendLine($"    ld.param.u64 %b_{p}, [p_{p}];");
            sb.AppendLine($"    cvta.to.global.u64 %b_{p}, %b_{p};");
            sb.AppendLine($"    add.u64 %a_{p}, %b_{p}, %off;");
        }

        foreach (var s in scalars)
        {
            sb.AppendLine($"    ld.param.{s.Type} %s_{s.Name}, [p_{s.Name}];");
        }

        AppendBody(sb, body);
        sb.AppendLine("DONE:");
        sb.AppendLine("    ret;");
        sb.AppendLine("}");
        sb.AppendLine();
    }

    /// <summary>
    /// Combines <paramref name="reg"/> over a warp with add, max or min by butterflies (<see cref="BlockReduce(string, string, string, string)"/>'s first
    /// stage: for a block of one warp the same result, bit for bit); every lane ends with it. Uses %bf0.
    /// </summary>
    private static string WarpReduce(string reg, string op)
    {
        var s = new StringBuilder();
        foreach (int offset in new[] { 16, 8, 4, 2, 1 })
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"shfl.sync.bfly.b32 %bf0, {reg}, {offset}, 31, 0xffffffff;");
            s.AppendLine($"{op}.f32 {reg}, {reg}, %bf0;");
        }

        return s.ToString();
    }

    /// <summary>
    /// Loop of this thread over columns tid, tid + nt, … below <paramref name="limit"/> of the row at
    /// <paramref name="rowPtr"/>: %r6 = column, %rd5 = its address, %f2 = its value. "bra {label}_NEXT" continues.
    /// </summary>
    private static string StridedLoop(string label, string rowPtr, string limit, string body) => $"""
        mov.u32 %r6, %tx;
        {label}:
        setp.ge.u32 %p1, %r6, {limit};
        @%p1 bra {label}_END;
        mul.wide.u32 %rd5, %r6, 4;
        add.u64 %rd5, %rd5, {rowPtr};
        ld.global.f32 %f2, [%rd5];
        {body}
        {label}_NEXT:
        add.u32 %r6, %r6, %nt;
        bra {label};
        {label}_END:
        """;

    /// <summary>
    /// Combines <paramref name="reg"/> over the block with add, max or min; every thread ends with the result. All
    /// threads of the block must reach it. Uses %bf*, %br*, %bp* and the block's reduction slots.
    /// </summary>
    private static string BlockReduce(string label, string reg, string op, string identity)
    {
        var s = new StringBuilder();
        foreach (int offset in new[] { 16, 8, 4, 2, 1 })
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"shfl.sync.bfly.b32 %bf0, {reg}, {offset}, 31, 0xffffffff;");
            s.AppendLine($"{op}.f32 {reg}, {reg}, %bf0;");
        }

        s.Append($"""
            setp.eq.u32 %bp0, %lane, 0;
            shl.b32 %br0, %warp, 2;
            add.u32 %br0, %br0, %sb;
            @%bp0 st.shared.f32 [%br0], {reg};
            bar.sync 0;
            mov.f32 {reg}, {identity};
            mov.u32 %br1, 0;
            {label}:
            setp.ge.u32 %bp1, %br1, %nwarps;
            @%bp1 bra {label}_END;
            shl.b32 %br0, %br1, 2;
            add.u32 %br0, %br0, %sb;
            ld.shared.f32 %bf0, [%br0];
            {op}.f32 {reg}, {reg}, %bf0;
            add.u32 %br1, %br1, 1;
            bra {label};
            {label}_END:
            bar.sync 0;
            """);
        return s.ToString();
    }

    /// <summary>
    /// Arg-max over the block of (<paramref name="value"/>, <paramref name="index"/>) pairs: the larger value wins,
    /// on ties the smaller index (as unsigned, so -1 loses). Every thread ends with the winner.
    /// </summary>
    private static string BlockArgMax(string label, string value, string index)
    {
        const string Better = """
            setp.gt.f32 %bp0, %bf0, {0};
            setp.eq.f32 %bp1, %bf0, {0};
            setp.lt.u32 %bp2, %br2, {1};
            and.pred %bp1, %bp1, %bp2;
            or.pred %bp0, %bp0, %bp1;
            selp.f32 {0}, %bf0, {0}, %bp0;
            selp.b32 {1}, %br2, {1}, %bp0;
            """;
        var s = new StringBuilder();
        foreach (int offset in new[] { 16, 8, 4, 2, 1 })
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"shfl.sync.bfly.b32 %bf0, {value}, {offset}, 31, 0xffffffff;");
            s.AppendLine(CultureInfo.InvariantCulture, $"shfl.sync.bfly.b32 %br2, {index}, {offset}, 31, 0xffffffff;");
            s.AppendLine(string.Format(Better, value, index));
        }

        s.Append($"""
            setp.eq.u32 %bp3, %lane, 0;
            shl.b32 %br0, %warp, 2;
            add.u32 %br3, %br0, %sb;
            @%bp3 st.shared.f32 [%br3], {value};
            add.u32 %br3, %br0, %sbi;
            @%bp3 st.shared.b32 [%br3], {index};
            bar.sync 0;
            ld.shared.f32 {value}, [%sb];
            ld.shared.b32 {index}, [%sbi];
            mov.u32 %br1, 1;
            {label}:
            setp.ge.u32 %bp3, %br1, %nwarps;
            @%bp3 bra {label}_END;
            shl.b32 %br0, %br1, 2;
            add.u32 %br3, %br0, %sb;
            ld.shared.f32 %bf0, [%br3];
            add.u32 %br3, %br0, %sbi;
            ld.shared.b32 %br2, [%br3];
            """ + "\n" + string.Format(Better, value, index) + "\n" + $"""
            add.u32 %br1, %br1, 1;
            bra {label};
            {label}_END:
            bar.sync 0;
            """);
        return s.ToString();
    }

    /// <summary>Largest head size <c>attention_decode_f32</c> handles (8 dimensions per lane).</summary>
    public const int DecodeMaxDim = 256;

    // y[b][c, r] = x[b][r, c] for x [batch][rows, cols]: 32 × 32 tiles through shared memory (padded to 33, so both the
    // row-wise reads and the column-wise writes are conflict-free and coalesced). Block 32 × 8, grid (⌈cols / 32⌉,
    // ⌈rows / 32⌉, batch); batch strides in elements.
    private static void Transpose(StringBuilder sb)
    {
        var s = new StringBuilder();
        s.AppendLine("""
            .visible .entry transpose_f32(
                .param .u64 p_x, .param .u64 p_y, .param .u32 p_rows, .param .u32 p_cols, .param .u64 p_sx, .param .u64 p_sy
            )
            {
                .reg .pred %p<4>;
                .reg .b32 %r<24>;
                .reg .b64 %rd<12>;
                .reg .f32 %f<2>;
                .shared .align 4 .f32 transpose_f32_t[1056];
                ld.param.u64 %rd1, [p_x];
                ld.param.u64 %rd2, [p_y];
                cvta.to.global.u64 %rd1, %rd1;
                cvta.to.global.u64 %rd2, %rd2;
                ld.param.u32 %r1, [p_rows];
                ld.param.u32 %r2, [p_cols];
                ld.param.u64 %rd3, [p_sx];
                ld.param.u64 %rd4, [p_sy];
                mov.u32 %r3, %ctaid.z;
                cvt.u64.u32 %rd5, %r3;
                mul.lo.u64 %rd6, %rd5, %rd3;
                shl.b64 %rd6, %rd6, 2;
                add.u64 %rd1, %rd1, %rd6;
                mul.lo.u64 %rd6, %rd5, %rd4;
                shl.b64 %rd6, %rd6, 2;
                add.u64 %rd2, %rd2, %rd6;
                mov.u32 %r4, %tid.x;
                mov.u32 %r5, %tid.y;
                mov.u32 %r6, %ctaid.x;
                shl.b32 %r6, %r6, 5;
                mov.u32 %r7, %ctaid.y;
                shl.b32 %r7, %r7, 5;
                mov.u32 %r8, transpose_f32_t;
            """);
        for (int i = 0; i < 4; i++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"""
                    add.u32 %r9, %r5, {8 * i};
                    add.u32 %r10, %r7, %r9;
                    add.u32 %r11, %r6, %r4;
                    setp.lt.u32 %p1, %r10, %r1;
                    setp.lt.and.u32 %p1, %r11, %r2, %p1;
                    mul.wide.u32 %rd7, %r10, %r2;
                    cvt.u64.u32 %rd8, %r11;
                    add.u64 %rd7, %rd7, %rd8;
                    shl.b64 %rd7, %rd7, 2;
                    add.u64 %rd7, %rd7, %rd1;
                    mov.f32 %f1, 0f00000000;
                    @%p1 ld.global.f32 %f1, [%rd7];
                    mul.lo.u32 %r12, %r9, 33;
                    add.u32 %r12, %r12, %r4;
                    shl.b32 %r12, %r12, 2;
                    add.u32 %r12, %r12, %r8;
                    st.shared.f32 [%r12], %f1;
                """);
        }

        s.AppendLine("bar.sync 0;");
        for (int i = 0; i < 4; i++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"""
                    add.u32 %r9, %r5, {8 * i};
                    add.u32 %r10, %r6, %r9;
                    add.u32 %r11, %r7, %r4;
                    setp.lt.u32 %p1, %r10, %r2;
                    setp.lt.and.u32 %p1, %r11, %r1, %p1;
                    mul.lo.u32 %r12, %r4, 33;
                    add.u32 %r12, %r12, %r9;
                    shl.b32 %r12, %r12, 2;
                    add.u32 %r12, %r12, %r8;
                    ld.shared.f32 %f1, [%r12];
                    mul.wide.u32 %rd7, %r10, %r1;
                    cvt.u64.u32 %rd8, %r11;
                    add.u64 %rd7, %rd7, %rd8;
                    shl.b64 %rd7, %rd7, 2;
                    add.u64 %rd7, %rd7, %rd2;
                    @%p1 st.global.f32 [%rd7], %f1;
                """);
        }

        s.AppendLine("""
                ret;
            }
            """);
        sb.Append(s);
        sb.AppendLine();
    }

    // total[0] += Σ x²: blocks stride over x (n = blocks, fixed by the count), reduce; with `direct` (one block) it adds its
    // sum to total, else it stores it in partials[block] for sum_blocks_f32 (rule 86: no atomics).
    private static void SumSquares(StringBuilder sb) =>
        RowBlock(sb, "sumsq_f32", ["x", "total", "partials"], [("u32", "count"), ("u32", "direct")], $"""
            mov.f32 %f1, {Zero};
            mad.lo.u32 %r1, %row, %nt, %tx;
            mul.lo.u32 %r2, %n, %nt;
            SQ:
            setp.ge.u32 %p1, %r1, %s_count;
            @%p1 bra SQ_END;
            mul.wide.u32 %rd1, %r1, 4;
            add.u64 %rd1, %rd1, %b_x;
            ld.global.f32 %f2, [%rd1];
            fma.rn.f32 %f1, %f2, %f2, %f1;
            add.u32 %r1, %r1, %r2;
            bra SQ;
            SQ_END:
            {BlockReduce("RS", "%f1", "add", Zero)}
            setp.ne.u32 %p2, %tx, 0;
            @%p2 bra SQ_DONE;
            setp.eq.u32 %p3, %s_direct, 0;
            @%p3 bra SQ_PART;
            ld.global.f32 %f3, [%b_total];
            add.f32 %f3, %f3, %f1;
            st.global.f32 [%b_total], %f3;
            bra SQ_DONE;
            SQ_PART:
            st.global.f32 [%a_partials], %f1;
            SQ_DONE:
            """);

    // out[0] = scale · Σ partials (accumulate: out[0] += it), one block: each thread adds partials tx, tx + nt, … in order,
    // then the block's fixed reduction; the second pass of sum_f32, sumsq_f32 and multi_sumsq_f32.
    private static void SumBlocks(StringBuilder sb) =>
        RowBlock(sb, "sum_blocks_f32", ["partials", "out"], [("u32", "count"), ("f32", "scale"), ("u32", "accumulate")], $"""
            mov.f32 %f1, {Zero};
            mov.u32 %r1, %tx;
            SB:
            setp.ge.u32 %p1, %r1, %s_count;
            @%p1 bra SB_END;
            mul.wide.u32 %rd1, %r1, 4;
            add.u64 %rd1, %rd1, %b_partials;
            ld.global.f32 %f2, [%rd1];
            add.f32 %f1, %f1, %f2;
            add.u32 %r1, %r1, %nt;
            bra SB;
            SB_END:
            {BlockReduce("SR", "%f1", "add", Zero)}
            setp.ne.u32 %p2, %tx, 0;
            @%p2 bra SB_DONE;
            mul.f32 %f1, %f1, %s_scale;
            setp.eq.u32 %p3, %s_accumulate, 0;
            @%p3 bra SB_STORE;
            ld.global.f32 %f3, [%b_out];
            add.f32 %f1, %f3, %f1;
            SB_STORE:
            st.global.f32 [%b_out], %f1;
            SB_DONE:
            """);

    // y[j] += Σ_c partials[c · cols + j] over the chunks in order: the second pass of the chunked column sums
    // (sum_cols_strided_f32, layernorm_bwd_params_f32) when there is more than one chunk.
    private static void FoldChunks(StringBuilder sb) =>
        Elementwise(sb, "fold_chunks_f32", ["partials", "y"], [("u32", "cols"), ("u32", "chunks")], """
            mov.f32 %f1, 0f00000000;
            mov.u32 %r5, 0;
            FOLD:
            setp.ge.u32 %p1, %r5, %s_chunks;
            @%p1 bra FOLDED;
            mad.lo.u32 %r6, %r5, %s_cols, %i;
            mul.wide.u32 %rd1, %r6, 4;
            add.u64 %rd1, %b_partials, %rd1;
            ld.global.f32 %f2, [%rd1];
            add.f32 %f1, %f1, %f2;
            add.u32 %r5, %r5, 1;
            bra FOLD;
            FOLDED:
            ld.global.f32 %f3, [%a_y];
            add.f32 %f3, %f3, %f1;
            st.global.f32 [%a_y], %f3;
            """);

    // Many tensors in one launch (the optimizer over every adapter matrix): block b takes chunk b, 4096 elements of one
    // tensor, from p_chunks ([tensor index, first element] as u32 pairs). p_table holds per tensor 40 bytes: the parameter,
    // gradient, first- and second-moment pointers (u64) and the element count (u32).
    private const string ChunkStart = """
        mul.wide.u32 %rd1, %row, 8;
        add.u64 %rd1, %rd1, %b_chunks;
        ld.global.u32 %r10, [%rd1];
        ld.global.u32 %r11, [%rd1+4];
        mul.wide.u32 %rd2, %r10, 40;
        add.u64 %rd2, %rd2, %b_table;
        ld.global.u32 %r12, [%rd2+32];
        add.u32 %r13, %r11, 4096;
        min.u32 %r13, %r13, %r12;
        """;

    // partials[chunk] = Σ g² over each chunk of every tensor's gradient (sum_blocks_f32 adds them in chunk order).
    private static void MultiSumSquares(StringBuilder sb) =>
        RowBlock(sb, "multi_sumsq_f32", ["chunks", "table", "partials"], [], $"""
            {ChunkStart}
            ld.global.u64 %rd3, [%rd2+8];
            cvta.to.global.u64 %rd3, %rd3;
            mov.f32 %f1, {Zero};
            add.u32 %r1, %r11, %tx;
            MSQ:
            setp.ge.u32 %p1, %r1, %r13;
            @%p1 bra MSQ_END;
            mul.wide.u32 %rd4, %r1, 4;
            add.u64 %rd4, %rd4, %rd3;
            ld.global.f32 %f2, [%rd4];
            fma.rn.f32 %f1, %f2, %f2, %f1;
            add.u32 %r1, %r1, %nt;
            bra MSQ;
            MSQ_END:
            {BlockReduce("MS", "%f1", "add", Zero)}
            setp.eq.u32 %p2, %tx, 0;
            @%p2 st.global.f32 [%a_partials], %f1;
            """);

    // AdamW over every tensor: g · factor[0] (the clipping factor), p · decay (decoupled weight decay), the moments and
    // the step as adam_f32 computes them; with p_zero ≠ 0 the gradient is zeroed for the next step.
    private static void MultiAdamW(StringBuilder sb) =>
        RowBlock(sb, "multi_adamw_f32", ["chunks", "table", "factor"],
            [("f32", "lr"), ("f32", "decay"), ("f32", "b1"), ("f32", "b2"), ("f32", "c1"), ("f32", "c2"), ("f32", "eps"), ("u32", "zero")], $"""
            {ChunkStart}
            ld.global.u64 %rd3, [%rd2];
            ld.global.u64 %rd4, [%rd2+8];
            ld.global.u64 %rd5, [%rd2+16];
            ld.global.u64 %rd6, [%rd2+24];
            cvta.to.global.u64 %rd3, %rd3;
            cvta.to.global.u64 %rd4, %rd4;
            cvta.to.global.u64 %rd5, %rd5;
            cvta.to.global.u64 %rd6, %rd6;
            ld.global.f32 %f10, [%b_factor];
            setp.ne.u32 %p3, %s_zero, 0;
            add.u32 %r1, %r11, %tx;
            MAD:
            setp.ge.u32 %p1, %r1, %r13;
            @%p1 bra MAD_END;
            mul.wide.u32 %rd7, %r1, 4;
            add.u64 %rd8, %rd3, %rd7;
            add.u64 %rd9, %rd4, %rd7;
            add.u64 %rd10, %rd5, %rd7;
            add.u64 %rd11, %rd6, %rd7;
            ld.global.f32 %f1, [%rd8];
            ld.global.f32 %f2, [%rd9];
            ld.global.f32 %f3, [%rd10];
            ld.global.f32 %f4, [%rd11];
            mul.f32 %f2, %f2, %f10;
            mul.f32 %f1, %f1, %s_decay;
            mul.f32 %f5, %f2, %s_c1;
            fma.rn.f32 %f3, %s_b1, %f3, %f5;
            mul.f32 %f6, %f2, %f2;
            mul.f32 %f6, %f6, %s_c2;
            fma.rn.f32 %f4, %s_b2, %f4, %f6;
            sqrt.rn.f32 %f7, %f4;
            add.f32 %f7, %f7, %s_eps;
            div.rn.f32 %f8, %f3, %f7;
            mul.f32 %f8, %f8, %s_lr;
            sub.f32 %f1, %f1, %f8;
            st.global.f32 [%rd10], %f3;
            st.global.f32 [%rd11], %f4;
            st.global.f32 [%rd8], %f1;
            @%p3 st.global.f32 [%rd9], {Zero};
            add.u32 %r1, %r1, %nt;
            bra MAD;
            MAD_END:
            """);

    // y[j] += Σ_r x[r·ld + j]: thread = column (x = blocks of BlockSize columns), grid y = chunks of rows; one chunk adds to
    // y, several store their sums in partials[chunk · cols + j] for fold_chunks_f32 (rule 86: no atomics).
    private static void SumColumnsStrided(StringBuilder sb) => sb.AppendLine(CultureInfo.InvariantCulture, $$"""
        .visible .entry sum_cols_strided_f32(
            .param .u64 p_x, .param .u64 p_y, .param .u64 p_partials, .param .u32 p_rows, .param .u32 p_cols, .param .u32 p_ld, .param .u32 p_chunk
        )
        {
            .reg .pred %p<4>;
            .reg .b32 %r<16>;
            .reg .b64 %rd<12>;
            .reg .f32 %f<4>;
            ld.param.u64 %rd1, [p_x];
            ld.param.u64 %rd2, [p_y];
            cvta.to.global.u64 %rd1, %rd1;
            cvta.to.global.u64 %rd2, %rd2;
            ld.param.u32 %r1, [p_rows];
            ld.param.u32 %r2, [p_cols];
            ld.param.u32 %r3, [p_ld];
            ld.param.u32 %r4, [p_chunk];
            mov.u32 %r5, %ctaid.x;
            mov.u32 %r6, %tid.x;
            mad.lo.u32 %r7, %r5, {{BlockSize}}, %r6;
            setp.ge.u32 %p1, %r7, %r2;
            @%p1 bra DONE;
            mov.u32 %r8, %ctaid.y;
            mul.lo.u32 %r9, %r8, %r4;
            add.u32 %r10, %r9, %r4;
            min.u32 %r10, %r10, %r1;
            mov.f32 %f1, 0f00000000;
        ROWS:
            setp.ge.u32 %p2, %r9, %r10;
            @%p2 bra ROWS_END;
            mul.wide.u32 %rd3, %r9, %r3;
            cvt.u64.u32 %rd4, %r7;
            add.u64 %rd3, %rd3, %rd4;
            shl.b64 %rd3, %rd3, 2;
            add.u64 %rd3, %rd3, %rd1;
            ld.global.f32 %f2, [%rd3];
            add.f32 %f1, %f1, %f2;
            add.u32 %r9, %r9, 1;
            bra ROWS;
        ROWS_END:
            mov.u32 %r11, %nctaid.y;
            setp.ne.u32 %p3, %r11, 1;
            @%p3 bra PARTIAL;
            mul.wide.u32 %rd5, %r7, 4;
            add.u64 %rd5, %rd5, %rd2;
            ld.global.f32 %f3, [%rd5];
            add.f32 %f3, %f3, %f1;
            st.global.f32 [%rd5], %f3;
            bra DONE;
        PARTIAL:
            ld.param.u64 %rd6, [p_partials];
            cvta.to.global.u64 %rd6, %rd6;
            mad.lo.u32 %r12, %r8, %r2, %r7;
            mul.wide.u32 %rd7, %r12, 4;
            add.u64 %rd6, %rd6, %rd7;
            st.global.f32 [%rd6], %f1;
        DONE:
            ret;
        }
        """);

    private static void BuildRows(StringBuilder sb)
    {
        SumColumnsStrided(sb);
        SumSquares(sb);
        SumBlocks(sb);
        FoldChunks(sb);
        MultiSumSquares(sb);
        MultiAdamW(sb);
        Transpose(sb);
        GemvNN(sb);
        GemvNN(sb, multi: true);
        GemvNT(sb);
        AttentionDecode(sb);
        AttentionDecode(sb, rows: true);
        AttentionDecode(sb, quantDigits: 1);
        AttentionDecode(sb, quantDigits: 2);
        AttentionFlash(sb);
        AttentionFlash(sb, fours: true);
        AttentionBackward(sb);
        AttentionSpans(sb);
        AttentionSpansBackward(sb);
        Gemm(sb, "gemm128_f32", 128, 8);
        Gemm(sb, "gemm64_f32", 64, 4);
    }

    /// <summary>Largest head size <c>attention_flash_f32</c> handles (4 dimensions per lane).</summary>
    public const int FlashMaxDim = 128;

    // The attention kernels' sliding window and soft-cap (see AttentionVariant): `window` 0 for none, else a query whose
    // causal limit is `end` (exclusive) starts at max(end - window, 0); `softcap` 0 for none, else each scaled score s
    // becomes cap · tanh(s / cap) before the softmax. Both are uniform per launch and predicated, so plain attention runs
    // the same instructions to the same results as before they were added.

    // %{start} = max(end - window, 0) with a window, else 0 (`pred` a scratch predicate).
    private static string WindowStartPtx(string start, string end, string window, string pred) => $"""
        mov.u32 {start}, 0;
        setp.gt.u32 {pred}, {end}, {window};
        setp.ne.and.u32 {pred}, {window}, 0, {pred};
        @{pred} sub.u32 {start}, {end}, {window};
        """;

    // value = cap · tanh(value / cap) where `capped` holds (cap > 0); tanh(x) = 1 - 2 / (2^(2x·log2 e) + 1), as tanh_f32
    // (±1 for large |x|). `temp` is a scratch float register.
    private static string SoftcapPtx(string value, string cap, string capped, string temp) => $"""
        @{capped} div.rn.f32 {temp}, {value}, {cap};
        @{capped} mul.f32 {temp}, {temp}, {F(2.8853900817779268f)};
        @{capped} ex2.approx.ftz.f32 {temp}, {temp};
        @{capped} add.f32 {temp}, {temp}, {One};
        @{capped} rcp.rn.f32 {temp}, {temp};
        @{capped} fma.rn.f32 {temp}, {temp}, {F(-2f)}, {One};
        @{capped} mul.f32 {value}, {temp}, {cap};
        """;

    // gradient ·= 1 - (score / cap)² where `capped` holds: the cap's slope, given the capped score.
    private static string SoftcapSlopePtx(string gradient, string score, string cap, string capped, string temp) => $"""
        @{capped} div.rn.f32 {temp}, {score}, {cap};
        @{capped} mul.f32 {temp}, {temp}, {temp};
        @{capped} sub.f32 {temp}, {One}, {temp};
        @{capped} mul.f32 {gradient}, {gradient}, {temp};
        """;

    /// <summary>Query rows per <c>attention_flash_f32</c> block, and key positions per tile.</summary>
    public const int FlashTile = 32;

    // Tiled attention (as in FlashAttention): o[h, i] = Σ_c softmax(scale · q[h, i] · k[h, c]) · v[h, c] over positions
    // c ≤ position[0] + (i % steps) (and < capacity), for q [heads, rowsPerHead, dim] and k, v [heads, capacity, dim];
    // with a window (p_window) from each row's window start (%lo per row; the block's tiles from its smallest), the
    // scores soft-capped with a cap (p_softcap).
    // A block of 4 warps takes 32 query rows (8 per warp) of one head and walks the keys in tiles of 32 positions held
    // in shared memory (keys transposed): lane p scores position p against the warp's 8 rows, the running maximum and
    // sum update per row (online softmax), and the lanes then split the head dimension to add Σ_p weight_p · v_p.
    // Every query row reads each key and value once per block instead of once per row. Optionally stores each row's
    // log-sum-exp (for a backward pass). Grid: x = ⌈rowsPerHead / 32⌉, y = heads.
    private static void AttentionFlash(StringBuilder sb, bool fours = false)
    {
        const int T = FlashTile, D = FlashMaxDim, Rows = 8;
        string name = fours ? "attention_flash4_f32" : "attention_flash_f32";
        var s = new StringBuilder();
        s.AppendLine(CultureInfo.InvariantCulture, $$"""
            .visible .entry {{name}}(
                .param .u64 p_q, .param .u64 p_k, .param .u64 p_v, .param .u64 p_pos, .param .u64 p_o, .param .u64 p_lse,
                .param .u32 p_rph, .param .u32 p_steps, .param .u32 p_cap, .param .u32 p_dim, .param .f32 p_scale,
                .param .u32 p_window, .param .f32 p_softcap
            )
            {
                .reg .pred %p<16>;
                .reg .b32 %lo<{{Rows}}>;
                .reg .b32 %window;
                .reg .f32 %softcap, %captmp;
                .reg .pred %capped, %windowed;
                .reg .f32 %o<{{Rows * 4}}>;
                .reg .f32 %m<{{Rows}}>;
                .reg .f32 %l<{{Rows}}>;
                .reg .f32 %s<{{Rows}}>;
                .reg .f32 %f<16>;
                .reg .f32 %pv<4>;
                .reg .b32 %r<48>;
                .reg .b64 %rd<24>;
                .reg .pred %dv<4>;
                .reg .f32 %w<{{Rows}}>;
                .reg .f32 %c<{{Rows}}>;
                .reg .f32 %q<4>;
                .reg .f32 %kk<4>;
                .reg .b32 %x<8>;
                .shared .align 16 .f32 fa_q[{{T * D}}];
                .shared .align 16 .f32 fa_k[{{T * D}}];
                .shared .align 16 .f32 fa_v[{{T * D}}];
                ld.param.u64 %rd1, [p_q];
                ld.param.u64 %rd2, [p_k];
                ld.param.u64 %rd3, [p_v];
                ld.param.u64 %rd4, [p_pos];
                ld.param.u64 %rd5, [p_o];
                ld.param.u64 %rd6, [p_lse];
                cvta.to.global.u64 %rd1, %rd1;
                cvta.to.global.u64 %rd2, %rd2;
                cvta.to.global.u64 %rd3, %rd3;
                cvta.to.global.u64 %rd4, %rd4;
                cvta.to.global.u64 %rd5, %rd5;
                setp.ne.u64 %p15, %rd6, 0;
                @%p15 cvta.to.global.u64 %rd6, %rd6;
                ld.param.u32 %r1, [p_rph];
                ld.param.u32 %r2, [p_steps];
                ld.param.u32 %r3, [p_cap];
                ld.param.u32 %r4, [p_dim];
                ld.param.f32 %f15, [p_scale];
                ld.param.u32 %window, [p_window];
                ld.param.f32 %softcap, [p_softcap];
                setp.gt.f32 %capped, %softcap, 0f00000000;
                ld.global.f32 %f1, [%rd4];
                cvt.rzi.u32.f32 %r5, %f1;
                mov.u32 %r6, %tid.x;
                and.b32 %r7, %r6, 31;
                shr.u32 %r8, %r6, 5;
                mov.u32 %r9, %ctaid.x;
                shl.b32 %r9, %r9, {{(int)Math.Log2(T)}};
                mov.u32 %r10, %ctaid.y;
                mul.lo.u32 %r11, %r10, %r1;
                mul.lo.u32 %r12, %r10, %r3;
                cvt.u64.u32 %rd7, %r11;
                cvt.u64.u32 %rd8, %r4;
                mul.lo.u64 %rd9, %rd7, %rd8;
                shl.b64 %rd9, %rd9, 2;
                add.u64 %rd10, %rd1, %rd9;
                add.u64 %rd11, %rd5, %rd9;
                cvt.u64.u32 %rd7, %r12;
                mul.lo.u64 %rd12, %rd7, %rd8;
                shl.b64 %rd12, %rd12, 2;
                add.u64 %rd13, %rd2, %rd12;
                add.u64 %rd14, %rd3, %rd12;
                mul.lo.u32 %r13, %r4, {{T}};
            """);
        // Query tile: fa_q[r, d] for rows row0 + r (zeros past the head's rows); `fours` (dim a multiple of 4): four values
        // a thread's load and store, %x0 = dim / 4, %x1 the tile's fours.
        if (fours)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $$"""
                    shr.u32 %x0, %r4, 2;
                    mul.lo.u32 %x1, %x0, {{T}};
                    mov.u32 %r14, %r6;
                QL:
                    setp.ge.u32 %p1, %r14, %x1;
                    @%p1 bra QL_END;
                    div.u32 %r15, %r14, %x0;
                    rem.u32 %r16, %r14, %x0;
                    add.u32 %r17, %r9, %r15;
                    setp.lt.u32 %p2, %r17, %r1;
                    mad.lo.u32 %r18, %r17, %x0, %r16;
                    mul.wide.u32 %rd15, %r18, 16;
                    add.u64 %rd15, %rd15, %rd10;
                    mov.f32 %q0, 0f00000000;
                    mov.f32 %q1, 0f00000000;
                    mov.f32 %q2, 0f00000000;
                    mov.f32 %q3, 0f00000000;
                    @%p2 ld.global.v4.f32 {%q0, %q1, %q2, %q3}, [%rd15];
                    shl.b32 %x2, %r16, 2;
                    mad.lo.u32 %r19, %r15, {{D}}, %x2;
                    shl.b32 %r19, %r19, 2;
                    mov.u32 %r20, fa_q;
                    add.u32 %r19, %r19, %r20;
                    st.shared.v4.f32 [%r19], {%q0, %q1, %q2, %q3};
                    add.u32 %r14, %r14, 128;
                    bra QL;
                QL_END:
                """);
        }
        else
        {
        s.AppendLine(CultureInfo.InvariantCulture, $$"""
                mov.u32 %r14, %r6;
            QL:
                setp.ge.u32 %p1, %r14, %r13;
                @%p1 bra QL_END;
                div.u32 %r15, %r14, %r4;
                rem.u32 %r16, %r14, %r4;
                add.u32 %r17, %r9, %r15;
                setp.lt.u32 %p2, %r17, %r1;
                mad.lo.u32 %r18, %r17, %r4, %r16;
                mul.wide.u32 %rd15, %r18, 4;
                add.u64 %rd15, %rd15, %rd10;
                mov.f32 %f2, 0f00000000;
                @%p2 ld.global.f32 %f2, [%rd15];
                mad.lo.u32 %r19, %r15, {{D}}, %r16;
                shl.b32 %r19, %r19, 2;
                mov.u32 %r20, fa_q;
                add.u32 %r19, %r19, %r20;
                st.shared.f32 [%r19], %f2;
                add.u32 %r14, %r14, 128;
                bra QL;
            QL_END:
            """);
        }

        // Per-row limits (last position each row may see) and the block's last position.
        for (int i = 0; i < Rows; i++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $$"""
                    mad.lo.u32 %r21, %r8, {{Rows}}, {{i}};
                    add.u32 %r21, %r21, %r9;
                    rem.u32 %r22, %r21, %r2;
                    add.u32 %r{{24 + i}}, %r5, %r22;
                    sub.u32 %r21, %r3, 1;
                    min.u32 %r21, %r21, %r{{24 + i}};
                    add.u32 %r21, %r21, 1;
                    {{WindowStartPtx(string.Create(CultureInfo.InvariantCulture, $"%lo{i}"), "%r21", "%window", "%windowed")}}
                    mov.f32 %m{{i}}, 0fFF800000;
                    mov.f32 %l{{i}}, 0f00000000;
                """);
            for (int j = 0; j < 4; j++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"    mov.f32 %o{i * 4 + j}, 0f00000000;");
            }
        }

        s.AppendLine(CultureInfo.InvariantCulture, $$"""
                add.u32 %r32, %r9, {{T - 1}};
                sub.u32 %r33, %r1, 1;
                min.u32 %r32, %r32, %r33;
                div.u32 %r34, %r9, %r2;
                div.u32 %r35, %r32, %r2;
                rem.u32 %r36, %r32, %r2;
                sub.u32 %r37, %r2, 1;
                setp.ne.u32 %p3, %r34, %r35;
                selp.b32 %r36, %r37, %r36, %p3;
                add.u32 %r36, %r36, %r5;
                sub.u32 %r33, %r3, 1;
                min.u32 %r36, %r36, %r33;
            """);
        for (int j = 0; j < 4; j++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"    add.u32 %r38, %r7, {32 * j};");
            s.AppendLine(CultureInfo.InvariantCulture, $"    setp.lt.u32 %dv{j}, %r38, %r4;");
        }

        // The block's first tile: the window start of its smallest step (its first row's, or step 0 when it wraps).
        s.AppendLine($$"""
                rem.u32 %r37, %r9, %r2;
                selp.b32 %r37, 0, %r37, %p3;
                add.u32 %r37, %r37, %r5;
                sub.u32 %r38, %r3, 1;
                min.u32 %r37, %r37, %r38;
                add.u32 %r37, %r37, 1;
                {{WindowStartPtx("%r39", "%r37", "%window", "%windowed")}}
            TILE:
                setp.gt.u32 %p4, %r39, %r36;
                @%p4 bra TILE_END;
                bar.sync 0;
            """);
        if (fours)
        {
            AttentionFlashFoursTile(s, T, D);
        }
        else
        {
        s.AppendLine(CultureInfo.InvariantCulture, $$"""
                mov.u32 %r14, %r6;
            KL:
                setp.ge.u32 %p1, %r14, %r13;
                @%p1 bra KL_END;
                div.u32 %r15, %r14, %r4;
                rem.u32 %r16, %r14, %r4;
                add.u32 %r17, %r39, %r15;
                setp.lt.u32 %p2, %r17, %r3;
                mov.f32 %f2, 0f00000000;
                mov.f32 %f3, 0f00000000;
            """);
        s.AppendLine("""
                mad.lo.u32 %r18, %r17, %r4, %r16;
                mul.wide.u32 %rd15, %r18, 4;
                add.u64 %rd16, %rd15, %rd13;
                add.u64 %rd17, %rd15, %rd14;
                @%p2 ld.global.f32 %f2, [%rd16];
                @%p2 ld.global.f32 %f3, [%rd17];
            """);
        s.AppendLine(CultureInfo.InvariantCulture, $$"""
                    mad.lo.u32 %r19, %r16, {{T}}, %r15;
                    shl.b32 %r19, %r19, 2;
                    mov.u32 %r20, fa_k;
                    add.u32 %r19, %r19, %r20;
                    st.shared.f32 [%r19], %f2;
                    mad.lo.u32 %r19, %r15, {{D}}, %r16;
                    shl.b32 %r19, %r19, 2;
                    mov.u32 %r20, fa_v;
                    add.u32 %r19, %r19, %r20;
                    st.shared.f32 [%r19], %f3;
                    add.u32 %r14, %r14, 128;
                    bra KL;
                KL_END:
                    bar.sync 0;
                """);
        }

        for (int i = 0; i < Rows; i++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"    mov.f32 %s{i}, 0f00000000;");
        }

        // Scores: lane = position; fa_k[d, lane], fa_q[warp·8 + i, d] (broadcast); ours: four dimensions at a time, unrolled.
        if (fours)
        {
            AttentionFlashFoursDot(s, T, D, Rows);
        }
        else
        {
        s.AppendLine(CultureInfo.InvariantCulture, $$"""
                mov.u32 %r40, fa_k;
                shl.b32 %r41, %r7, 2;
                add.u32 %r40, %r40, %r41;
                mov.u32 %r42, fa_q;
                mul.lo.u32 %r43, %r8, {{Rows * D * 4}};
                add.u32 %r42, %r42, %r43;
                mov.u32 %r44, 0;
            DOT:
                setp.ge.u32 %p5, %r44, %r4;
                @%p5 bra DOT_END;
                ld.shared.f32 %f4, [%r40];
            """);
        for (int i = 0; i < Rows; i++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"    ld.shared.f32 %f5, [%r42+{i * D * 4}];");
            s.AppendLine(CultureInfo.InvariantCulture, $"    fma.rn.f32 %s{i}, %f5, %f4, %s{i};");
        }

        s.AppendLine(CultureInfo.InvariantCulture, $$"""
                add.u32 %r40, %r40, {{T * 4}};
                add.u32 %r42, %r42, 4;
                add.u32 %r44, %r44, 1;
                bra DOT;
            DOT_END:
            """);
        }

        s.AppendLine(CultureInfo.InvariantCulture, $$"""
                add.u32 %r45, %r39, %r7;
                mov.u32 %r46, fa_v;
                shl.b32 %r47, %r7, 2;
                add.u32 %r46, %r46, %r47;
            """);
        for (int i = 0; i < Rows; i++)
        {
            // Mask, then the online softmax update for row i and its weighted values.
            s.AppendLine(CultureInfo.InvariantCulture, $$"""
                    setp.le.u32 %p6, %r45, %r{{24 + i}};
                    setp.lt.and.u32 %p6, %r45, %r3, %p6;
                    setp.ge.and.u32 %p6, %r45, %lo{{i}}, %p6;
                    mul.f32 %s{{i}}, %s{{i}}, %f15;
                    {{SoftcapPtx(string.Create(CultureInfo.InvariantCulture, $"%s{i}"), "%softcap", "%capped", "%captmp")}}
                    selp.f32 %s{{i}}, %s{{i}}, 0fFF800000, %p6;
                    mov.f32 %f6, %s{{i}};
                """);
            foreach (int offset in new[] { 16, 8, 4, 2, 1 })
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"    shfl.sync.bfly.b32 %f7, %f6, {offset}, 31, 0xffffffff;");
                s.AppendLine("    max.f32 %f6, %f6, %f7;");
            }

            s.AppendLine(CultureInfo.InvariantCulture, $$"""
                    max.f32 %f8, %m{{i}}, %f6;
                    setp.eq.f32 %p7, %f8, 0fFF800000;
                    selp.f32 %f9, 0f00000000, %f8, %p7;
                    sub.f32 %f10, %m{{i}}, %f9;
                    mul.f32 %f10, %f10, 0f3FB8AA3B;
                    ex2.approx.ftz.f32 %f10, %f10;
                    sub.f32 %f11, %s{{i}}, %f9;
                    mul.f32 %f11, %f11, 0f3FB8AA3B;
                    ex2.approx.ftz.f32 %f11, %f11;
                    mov.f32 %f12, %f11;
                """);
            foreach (int offset in new[] { 16, 8, 4, 2, 1 })
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"    shfl.sync.bfly.b32 %f7, %f12, {offset}, 31, 0xffffffff;");
                s.AppendLine("    add.f32 %f12, %f12, %f7;");
            }

            s.AppendLine(CultureInfo.InvariantCulture, $"    fma.rn.f32 %l{i}, %l{i}, %f10, %f12;");
            s.AppendLine(CultureInfo.InvariantCulture, $"    mov.f32 %m{i}, %f8;");
            for (int j = 0; j < 4; j++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"    mul.f32 %o{i * 4 + j}, %o{i * 4 + j}, %f10;");
            }

            if (fours)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"    mov.f32 %w{i}, %f11;");     // row i's weights: the values' pass below takes every row's
                continue;
            }

            s.AppendLine($"    mov.u32 %r47, %r46;");
            s.AppendLine("    mov.u32 %r20, 0;");
            s.AppendLine(CultureInfo.InvariantCulture, $"PV{i}:");
            s.AppendLine("    setp.ge.u32 %p8, %r20, 32;");
            s.AppendLine(CultureInfo.InvariantCulture, $"    @%p8 bra PV{i}_END;");
            s.AppendLine("    shfl.sync.idx.b32 %f13, %f11, %r20, 31, 0xffffffff;");
            // A register per dimension slot, all four loaded before any is used (one register written under the slots'
            // predicates made each load wait for the previous slot's fma); each output adds the same terms in order.
            for (int j = 0; j < 4; j++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"    @%dv{j} ld.shared.f32 %pv{j}, [%r47+{128 * j}];");
            }

            for (int j = 0; j < 4; j++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"    @%dv{j} fma.rn.f32 %o{i * 4 + j}, %f13, %pv{j}, %o{i * 4 + j};");
            }

            s.AppendLine(CultureInfo.InvariantCulture, $"    add.u32 %r47, %r47, {D * 4};");
            s.AppendLine("    add.u32 %r20, %r20, 1;");
            s.AppendLine(CultureInfo.InvariantCulture, $"    bra PV{i};");
            s.AppendLine(CultureInfo.InvariantCulture, $"PV{i}_END:");
        }

        if (fours)
        {
            AttentionFlashFoursValues(s, T, D, Rows);
        }

        s.AppendLine(CultureInfo.InvariantCulture, $$"""
                add.u32 %r39, %r39, {{T}};
                bra TILE;
            TILE_END:
            """);
        for (int i = 0; i < Rows; i++)
        {
            // o /= l; lse = m + ln l. Rows past the head's rows are not written.
            s.AppendLine(CultureInfo.InvariantCulture, $$"""
                    mad.lo.u32 %r21, %r8, {{Rows}}, {{i}};
                    add.u32 %r21, %r21, %r9;
                    setp.ge.u32 %p9, %r21, %r1;
                    @%p9 bra WRITTEN{{i}};
                    rcp.rn.f32 %f13, %l{{i}};
                    mul.lo.u32 %r22, %r21, %r4;
                    add.u32 %r22, %r22, %r7;
                    mul.wide.u32 %rd18, %r22, 4;
                    add.u64 %rd18, %rd18, %rd11;
                """);
            for (int j = 0; j < 4; j++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"    mul.f32 %f14, %o{i * 4 + j}, %f13;");
                s.AppendLine(CultureInfo.InvariantCulture, $"    @%dv{j} st.global.f32 [%rd18+{128 * j}], %f14;");
            }

            s.AppendLine(CultureInfo.InvariantCulture, $$"""
                    setp.eq.u32 %p10, %r7, 0;
                    and.pred %p10, %p10, %p15;
                    @!%p10 bra WRITTEN{{i}};
                    lg2.approx.ftz.f32 %f14, %l{{i}};
                    fma.rn.f32 %f14, %f14, 0f3F317218, %m{{i}};
                    add.u32 %r23, %r11, %r21;
                    mul.wide.u32 %rd19, %r23, 4;
                    add.u64 %rd19, %rd19, %rd6;
                    st.global.f32 [%rd19], %f14;
                WRITTEN{{i}}:
                """);
        }

        s.AppendLine("""
                ret;
            }
            """);
        sb.AppendLine(s.ToString());
    }

    // attention_flash4_f32's tile of keys and values (dim a multiple of 4): four values a thread's load of each, %x0 = dim
    // / 4 and %x1 the tile's fours; fa_v[key, d] stored four at a time, fa_k[d, key] (transposed) one at a time; keys past
    // the capacity zero.
    private static void AttentionFlashFoursTile(StringBuilder s, int t, int d) => s.AppendLine(CultureInfo.InvariantCulture, $$"""
            mov.u32 %r14, %r6;
        KL:
            setp.ge.u32 %p1, %r14, %x1;
            @%p1 bra KL_END;
            div.u32 %r15, %r14, %x0;
            rem.u32 %r16, %r14, %x0;
            add.u32 %r17, %r39, %r15;
            setp.lt.u32 %p2, %r17, %r3;
            mad.lo.u32 %r18, %r17, %x0, %r16;
            mul.wide.u32 %rd15, %r18, 16;
            add.u64 %rd16, %rd15, %rd13;
            add.u64 %rd17, %rd15, %rd14;
            mov.f32 %kk0, 0f00000000;
            mov.f32 %kk1, 0f00000000;
            mov.f32 %kk2, 0f00000000;
            mov.f32 %kk3, 0f00000000;
            mov.f32 %q0, 0f00000000;
            mov.f32 %q1, 0f00000000;
            mov.f32 %q2, 0f00000000;
            mov.f32 %q3, 0f00000000;
            @%p2 ld.global.v4.f32 {%kk0, %kk1, %kk2, %kk3}, [%rd16];
            @%p2 ld.global.v4.f32 {%q0, %q1, %q2, %q3}, [%rd17];
            shl.b32 %x2, %r16, 2;
            mad.lo.u32 %r19, %r15, {{d}}, %x2;
            shl.b32 %r19, %r19, 2;
            mov.u32 %r20, fa_v;
            add.u32 %r19, %r19, %r20;
            st.shared.v4.f32 [%r19], {%q0, %q1, %q2, %q3};
            mad.lo.u32 %r19, %x2, {{t}}, %r15;
            shl.b32 %r19, %r19, 2;
            mov.u32 %r20, fa_k;
            add.u32 %r19, %r19, %r20;
            st.shared.f32 [%r19], %kk0;
            st.shared.f32 [%r19+{{t * 4}}], %kk1;
            st.shared.f32 [%r19+{{2 * t * 4}}], %kk2;
            st.shared.f32 [%r19+{{3 * t * 4}}], %kk3;
            add.u32 %r14, %r14, 128;
            bra KL;
        KL_END:
            bar.sync 0;
        """);

    // attention_flash4_f32's scores: lane p's position against the warp's rows, four dimensions a step unrolled to the
    // largest head size (each step's four keys' values loaded, then each row's four query values at once by a broadcast
    // load); each score adds its terms in dimension order, as attention_flash_f32's does.
    private static void AttentionFlashFoursDot(StringBuilder s, int t, int d, int rows)
    {
        s.AppendLine(CultureInfo.InvariantCulture, $$"""
                mov.u32 %r40, fa_k;
                shl.b32 %r41, %r7, 2;
                add.u32 %r40, %r40, %r41;
                mov.u32 %r42, fa_q;
                mul.lo.u32 %r43, %r8, {{rows * d * 4}};
                add.u32 %r42, %r42, %r43;
            """);
        for (int g = 0; g < d / 4; g++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"    setp.le.u32 %p5, %r4, {4 * g};");
            s.AppendLine("    @%p5 bra DOT_END;");
            for (int j = 0; j < 4; j++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"    ld.shared.f32 %kk{j}, [%r40+{(4 * g + j) * t * 4}];");
            }

            for (int i = 0; i < rows; i++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"    ld.shared.v4.f32 {{%q0, %q1, %q2, %q3}}, [%r42+{i * d * 4 + 16 * g}];");
                for (int j = 0; j < 4; j++)
                {
                    s.AppendLine(CultureInfo.InvariantCulture, $"    fma.rn.f32 %s{i}, %q{j}, %kk{j}, %s{i};");
                }
            }
        }

        s.AppendLine("DOT_END:");
    }

    // attention_flash4_f32's values: for each of the tile's 32 positions in order, the lane's four dimensions of its value
    // loaded once and added to every row's output with the row's weight there (from the position's lane): each output
    // adds the same terms in the same order as attention_flash_f32's row by row pass.
    private static void AttentionFlashFoursValues(StringBuilder s, int t, int d, int rows)
    {
        for (int p = 0; p < t; p++)
        {
            for (int j = 0; j < 4; j++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"    @%dv{j} ld.shared.f32 %pv{j}, [%r46+{p * d * 4 + 128 * j}];");
            }

            for (int i = 0; i < rows; i++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"    shfl.sync.idx.b32 %f13, %w{i}, {p}, 31, 0xffffffff;");
                for (int j = 0; j < 4; j++)
                {
                    s.AppendLine(CultureInfo.InvariantCulture, $"    @%dv{j} fma.rn.f32 %o{i * 4 + j}, %f13, %pv{j}, %o{i * 4 + j};");
                }
            }
        }
    }

    // Backward of attention_flash_f32 (causal offset 0, keys and values [heads, capacity, dim]), recomputing the weights
    // from each row's log-sum-exp: P = exp(scale · q·k - lse), dS = P ∘ (dO·v - D) with D = Σ dO ∘ O per row, then
    // dV += Pᵀ dO, dK += scale · dSᵀ Q, dQ += scale · dS K. Three kernels, no atomics (deterministic):
    //   attn_bwd_d_f32   D per query row (one thread per row);
    //   attn_bwd_kv_f32  a block of 4 warps owns 16 keys (4 per warp) and walks the query rows in tiles of 32 held in
    //                    shared memory (rows padded to 129 floats, so lane-per-row and lane-per-dimension reads are
    //                    both conflict-free); grid x = ⌈capacity / 16⌉, y = heads;
    //   attn_bwd_q_f32   a block owns 32 query rows (8 per warp) and walks the keys in tiles of 32 held transposed in
    //                    shared memory (padded to 33); grid x = ⌈rowsPerHead / 32⌉, y = heads.
    private static void AttentionBackward(StringBuilder sb)
    {
        Elementwise(sb, "attn_bwd_d_f32", ["o", "dout", "dd"], [("u32", "dim")], $"""
            mul.lo.u32 %r5, %i, %s_dim;
            mul.wide.u32 %rd1, %r5, 4;
            add.u64 %rd2, %b_o, %rd1;
            add.u64 %rd3, %b_dout, %rd1;
            mov.f32 %f1, {Zero};
            mov.u32 %r6, 0;
            DL:
            setp.ge.u32 %p1, %r6, %s_dim;
            @%p1 bra DL_END;
            ld.global.f32 %f2, [%rd2];
            ld.global.f32 %f3, [%rd3];
            fma.rn.f32 %f1, %f2, %f3, %f1;
            add.u64 %rd2, %rd2, 4;
            add.u64 %rd3, %rd3, 4;
            add.u32 %r6, %r6, 1;
            bra DL;
            DL_END:
            st.global.f32 [%a_dd], %f1;
            """);
        AttentionBackwardKeys(sb);
        AttentionBackwardQueries(sb);
    }

    // Common prologue: pointers of this head (q, dout, dq [heads, rph, dim]; k, v, dk, dv [heads, cap, dim]; lse, dd
    // [heads, rph]), %r1 rph, %r2 steps, %r3 cap, %r4 dim, %f31 scale, %r6 tid, %r7 lane, %r8 warp, %r10 head; the
    // window in %r9 and the soft-cap in %f30, %p15 when there is a cap (see WindowStartPtx). With a window, row t sees key
    // p when t - p < window; with a cap, P = exp(s - lse) for the capped score s and dS takes the cap's slope.
    private const string BackwardParameters = """
            .param .u64 p_q, .param .u64 p_k, .param .u64 p_v, .param .u64 p_dout, .param .u64 p_lse, .param .u64 p_dd,
            .param .u64 p_dq, .param .u64 p_dk, .param .u64 p_dv,
            .param .u32 p_rph, .param .u32 p_steps, .param .u32 p_cap, .param .u32 p_dim, .param .f32 p_scale,
            .param .u32 p_window, .param .f32 p_softcap
        """;

    private static string BackwardPrologue => """
            ld.param.u32 %r1, [p_rph];
            ld.param.u32 %r2, [p_steps];
            ld.param.u32 %r3, [p_cap];
            ld.param.u32 %r4, [p_dim];
            ld.param.f32 %f31, [p_scale];
            ld.param.u32 %r9, [p_window];
            ld.param.f32 %f30, [p_softcap];
            setp.gt.f32 %p15, %f30, 0f00000000;
            mov.u32 %r6, %tid.x;
            and.b32 %r7, %r6, 31;
            shr.u32 %r8, %r6, 5;
            mov.u32 %r10, %ctaid.y;
            cvt.u64.u32 %rd30, %r4;
            mul.lo.u32 %r11, %r10, %r1;
            cvt.u64.u32 %rd29, %r11;
            mul.lo.u64 %rd28, %rd29, %rd30;
            shl.b64 %rd28, %rd28, 2;
            mul.lo.u32 %r12, %r10, %r3;
            cvt.u64.u32 %rd29, %r12;
            mul.lo.u64 %rd27, %rd29, %rd30;
            shl.b64 %rd27, %rd27, 2;
            ld.param.u64 %rd1, [p_q];
            cvta.to.global.u64 %rd1, %rd1;
            add.u64 %rd1, %rd1, %rd28;
            ld.param.u64 %rd4, [p_dout];
            cvta.to.global.u64 %rd4, %rd4;
            add.u64 %rd4, %rd4, %rd28;
            ld.param.u64 %rd7, [p_dq];
            cvta.to.global.u64 %rd7, %rd7;
            add.u64 %rd7, %rd7, %rd28;
            ld.param.u64 %rd2, [p_k];
            cvta.to.global.u64 %rd2, %rd2;
            add.u64 %rd2, %rd2, %rd27;
            ld.param.u64 %rd3, [p_v];
            cvta.to.global.u64 %rd3, %rd3;
            add.u64 %rd3, %rd3, %rd27;
            ld.param.u64 %rd8, [p_dk];
            cvta.to.global.u64 %rd8, %rd8;
            add.u64 %rd8, %rd8, %rd27;
            ld.param.u64 %rd9, [p_dv];
            cvta.to.global.u64 %rd9, %rd9;
            add.u64 %rd9, %rd9, %rd27;
            mul.wide.u32 %rd26, %r11, 4;
            ld.param.u64 %rd5, [p_lse];
            cvta.to.global.u64 %rd5, %rd5;
            add.u64 %rd5, %rd5, %rd26;
            ld.param.u64 %rd6, [p_dd];
            cvta.to.global.u64 %rd6, %rd6;
            add.u64 %rd6, %rd6, %rd26;
        """;

    private static void AttentionBackwardKeys(StringBuilder sb)
    {
        const int Keys = 4, Stride = 129, QT = 32;
        var s = new StringBuilder();
        s.AppendLine(CultureInfo.InvariantCulture, $$"""
            .visible .entry attn_bwd_kv_f32(
            {{BackwardParameters}}
            )
            {
                .reg .pred %p<16>;
                .reg .pred %dv<4>;
                .reg .f32 %gk<{{Keys * 4}}>;
                .reg .f32 %gv<{{Keys * 4}}>;
                .reg .f32 %sp<{{Keys}}>;
                .reg .f32 %sd<{{Keys}}>;
                .reg .f32 %f<32>;
                .reg .b32 %r<48>;
                .reg .b64 %rd<32>;
                .shared .align 4 .f32 kv_q[{{QT * Stride}}];
                .shared .align 4 .f32 kv_do[{{QT * Stride}}];
            {{BackwardPrologue}}
                mov.u32 %r13, %ctaid.x;
                shl.b32 %r13, %r13, 4;
                shl.b32 %r14, %r8, 2;
                add.u32 %r14, %r14, %r13;
                mul.lo.u32 %r15, %r4, {{QT}};
                mov.u32 %r16, kv_q;
                mov.u32 %r17, kv_do;
            """);
        for (int j = 0; j < 4; j++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"    add.u32 %r18, %r7, {32 * j};");
            s.AppendLine(CultureInfo.InvariantCulture, $"    setp.lt.u32 %dv{j}, %r18, %r4;");
        }

        for (int i = 0; i < Keys * 4; i++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"    mov.f32 %gk{i}, 0f00000000;");
            s.AppendLine(CultureInfo.InvariantCulture, $"    mov.f32 %gv{i}, 0f00000000;");
        }

        // Query tiles; a tile is skipped when none of its rows reaches this block's first key.
        s.AppendLine(CultureInfo.InvariantCulture, $$"""
                mov.u32 %r19, 0;
            QT:
                setp.ge.u32 %p1, %r19, %r1;
                @%p1 bra QT_END;
                add.u32 %r20, %r19, {{QT - 1}};
                sub.u32 %r21, %r1, 1;
                min.u32 %r20, %r20, %r21;
                div.u32 %r21, %r19, %r2;
                div.u32 %r22, %r20, %r2;
                rem.u32 %r23, %r20, %r2;
                sub.u32 %r24, %r2, 1;
                setp.ne.u32 %p2, %r21, %r22;
                selp.b32 %r23, %r24, %r23, %p2;
                setp.lt.u32 %p2, %r23, %r13;
                @%p2 bra QT_NEXT;
                bar.sync 0;
                mov.u32 %r25, %r6;
            QL:
                setp.ge.u32 %p3, %r25, %r15;
                @%p3 bra QL_END;
                div.u32 %r26, %r25, %r4;
                rem.u32 %r27, %r25, %r4;
                add.u32 %r28, %r19, %r26;
                setp.lt.u32 %p4, %r28, %r1;
                mad.lo.u32 %r29, %r28, %r4, %r27;
                mul.wide.u32 %rd10, %r29, 4;
                add.u64 %rd11, %rd10, %rd1;
                add.u64 %rd12, %rd10, %rd4;
                mov.f32 %f1, 0f00000000;
                mov.f32 %f2, 0f00000000;
                @%p4 ld.global.f32 %f1, [%rd11];
                @%p4 ld.global.f32 %f2, [%rd12];
                mad.lo.u32 %r30, %r26, {{Stride}}, %r27;
                shl.b32 %r30, %r30, 2;
                add.u32 %r31, %r30, %r16;
                st.shared.f32 [%r31], %f1;
                add.u32 %r31, %r30, %r17;
                st.shared.f32 [%r31], %f2;
                add.u32 %r25, %r25, 128;
                bra QL;
            QL_END:
                bar.sync 0;
                add.u32 %r32, %r19, %r7;
                setp.lt.u32 %p5, %r32, %r1;
                rem.u32 %r33, %r32, %r2;
                mul.wide.u32 %rd13, %r32, 4;
                mov.f32 %f3, 0f00000000;
                mov.f32 %f4, 0f00000000;
                add.u64 %rd14, %rd13, %rd5;
                @%p5 ld.global.f32 %f3, [%rd14];
                add.u64 %rd14, %rd13, %rd6;
                @%p5 ld.global.f32 %f4, [%rd14];
                mul.lo.u32 %r34, %r7, {{Stride * 4}};
                add.u32 %r35, %r34, %r16;
                add.u32 %r36, %r34, %r17;
            """);
        for (int kk = 0; kk < Keys; kk++)
        {
            // Key p = %r14 + kk: s = q_lane · k_p, dp = dO_lane · v_p (k, v rows broadcast from global memory).
            s.AppendLine(CultureInfo.InvariantCulture, $$"""
                    add.u32 %r37, %r14, {{kk}};
                    setp.lt.u32 %p6, %r37, %r3;
                    min.u32 %r38, %r37, %r3;
                    sub.u32 %r39, %r3, 1;
                    min.u32 %r38, %r38, %r39;
                    mul.lo.u32 %r40, %r38, %r4;
                    mul.wide.u32 %rd15, %r40, 4;
                    add.u64 %rd16, %rd15, %rd2;
                    add.u64 %rd17, %rd15, %rd3;
                    mov.f32 %f5, 0f00000000;
                    mov.f32 %f6, 0f00000000;
                    mov.u32 %r41, %r35;
                    mov.u32 %r42, %r36;
                    mov.u32 %r43, 0;
                SD{{kk}}:
                    setp.ge.u32 %p7, %r43, %r4;
                    @%p7 bra SD{{kk}}_END;
                    ld.shared.f32 %f7, [%r41];
                    ld.global.f32 %f8, [%rd16];
                    fma.rn.f32 %f5, %f7, %f8, %f5;
                    ld.shared.f32 %f9, [%r42];
                    ld.global.f32 %f10, [%rd17];
                    fma.rn.f32 %f6, %f9, %f10, %f6;
                    add.u32 %r41, %r41, 4;
                    add.u32 %r42, %r42, 4;
                    add.u64 %rd16, %rd16, 4;
                    add.u64 %rd17, %rd17, 4;
                    add.u32 %r43, %r43, 1;
                    bra SD{{kk}};
                SD{{kk}}_END:
                    setp.le.u32 %p8, %r37, %r33;
                    and.pred %p8, %p8, %p5;
                    and.pred %p8, %p8, %p6;
                    sub.u32 %r5, %r33, %r37;
                    setp.lt.u32 %p14, %r5, %r9;
                    setp.eq.or.u32 %p14, %r9, 0, %p14;
                    and.pred %p8, %p8, %p14;
                    mul.f32 %f11, %f5, %f31;
                    {{SoftcapPtx("%f11", "%f30", "%p15", "%f26")}}
                    mov.f32 %f25, %f11;
                    sub.f32 %f11, %f11, %f3;
                    mul.f32 %f11, %f11, 0f3FB8AA3B;
                    ex2.approx.ftz.f32 %f11, %f11;
                    selp.f32 %sp{{kk}}, %f11, 0f00000000, %p8;
                    sub.f32 %f12, %f6, %f4;
                    mul.f32 %sd{{kk}}, %sp{{kk}}, %f12;
                    {{SoftcapSlopePtx(string.Create(CultureInfo.InvariantCulture, $"%sd{kk}"), "%f25", "%f30", "%p15", "%f26")}}
                """);
        }

        // dV_p += Σ_r P[r, p] dO[r], dK_p += Σ_r dS[r, p] Q[r] with the lanes splitting the dimension.
        s.AppendLine(CultureInfo.InvariantCulture, $$"""
                mov.u32 %r44, 0;
            RR:
                setp.ge.u32 %p9, %r44, {{QT}};
                @%p9 bra RR_END;
                mul.lo.u32 %r45, %r44, {{Stride * 4}};
                shl.b32 %r46, %r7, 2;
                add.u32 %r45, %r45, %r46;
                add.u32 %r46, %r45, %r16;
                add.u32 %r47, %r45, %r17;
            """);
        for (int j = 0; j < 4; j++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"    @%dv{j} ld.shared.f32 %f{13 + j}, [%r46+{128 * j}];");
            s.AppendLine(CultureInfo.InvariantCulture, $"    @%dv{j} ld.shared.f32 %f{17 + j}, [%r47+{128 * j}];");
        }

        for (int kk = 0; kk < Keys; kk++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"    shfl.sync.idx.b32 %f21, %sp{kk}, %r44, 31, 0xffffffff;");
            s.AppendLine(CultureInfo.InvariantCulture, $"    shfl.sync.idx.b32 %f22, %sd{kk}, %r44, 31, 0xffffffff;");
            for (int j = 0; j < 4; j++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"    fma.rn.f32 %gv{kk * 4 + j}, %f21, %f{17 + j}, %gv{kk * 4 + j};");
                s.AppendLine(CultureInfo.InvariantCulture, $"    fma.rn.f32 %gk{kk * 4 + j}, %f22, %f{13 + j}, %gk{kk * 4 + j};");
            }
        }

        s.AppendLine(CultureInfo.InvariantCulture, $$"""
                add.u32 %r44, %r44, 1;
                bra RR;
            RR_END:
            QT_NEXT:
                add.u32 %r19, %r19, {{QT}};
                bra QT;
            QT_END:
            """);
        for (int kk = 0; kk < Keys; kk++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $$"""
                    add.u32 %r37, %r14, {{kk}};
                    setp.ge.u32 %p10, %r37, %r3;
                    @%p10 bra KW{{kk}};
                    mad.lo.u32 %r40, %r37, %r4, %r7;
                    mul.wide.u32 %rd18, %r40, 4;
                    add.u64 %rd19, %rd18, %rd8;
                    add.u64 %rd20, %rd18, %rd9;
                """);
            for (int j = 0; j < 4; j++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $$"""
                        @%dv{{j}} ld.global.f32 %f23, [%rd19+{{128 * j}}];
                        @%dv{{j}} fma.rn.f32 %f23, %gk{{kk * 4 + j}}, %f31, %f23;
                        @%dv{{j}} st.global.f32 [%rd19+{{128 * j}}], %f23;
                        @%dv{{j}} ld.global.f32 %f24, [%rd20+{{128 * j}}];
                        @%dv{{j}} add.f32 %f24, %f24, %gv{{kk * 4 + j}};
                        @%dv{{j}} st.global.f32 [%rd20+{{128 * j}}], %f24;
                    """);
            }

            s.AppendLine(CultureInfo.InvariantCulture, $"KW{kk}:");
        }

        s.AppendLine("""
                ret;
            }
            """);
        sb.AppendLine(s.ToString());
    }

    private static void AttentionBackwardQueries(StringBuilder sb)
    {
        const int Rows = 8, KT = 32, Stride = 33, D = FlashMaxDim;
        var s = new StringBuilder();
        s.AppendLine(CultureInfo.InvariantCulture, $$"""
            .visible .entry attn_bwd_q_f32(
            {{BackwardParameters}}
            )
            {
                .reg .pred %p<16>;
                .reg .pred %dv<4>;
                .reg .f32 %gq<{{Rows * 4}}>;
                .reg .f32 %f<32>;
                .reg .f32 %pq<4>;
                .reg .b32 %r<48>;
                .reg .b64 %rd<32>;
                .shared .align 4 .f32 bq_k[{{D * Stride}}];
                .shared .align 4 .f32 bq_v[{{D * Stride}}];
            {{BackwardPrologue}}
                mov.u32 %r13, %ctaid.x;
                shl.b32 %r13, %r13, 5;
                mul.lo.u32 %r15, %r4, {{KT}};
                mov.u32 %r16, bq_k;
                mov.u32 %r17, bq_v;
                add.u32 %r20, %r13, {{KT - 1}};
                sub.u32 %r21, %r1, 1;
                min.u32 %r20, %r20, %r21;
                div.u32 %r21, %r13, %r2;
                div.u32 %r22, %r20, %r2;
                rem.u32 %r23, %r20, %r2;
                sub.u32 %r24, %r2, 1;
                setp.ne.u32 %p2, %r21, %r22;
                selp.b32 %r23, %r24, %r23, %p2;
                sub.u32 %r24, %r3, 1;
                min.u32 %r23, %r23, %r24;
            """);
        for (int j = 0; j < 4; j++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"    add.u32 %r18, %r7, {32 * j};");
            s.AppendLine(CultureInfo.InvariantCulture, $"    setp.lt.u32 %dv{j}, %r18, %r4;");
        }

        for (int i = 0; i < Rows * 4; i++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"    mov.f32 %gq{i}, 0f00000000;");
        }

        s.AppendLine(CultureInfo.InvariantCulture, $$"""
                mov.u32 %r19, 0;
            KT:
                setp.gt.u32 %p1, %r19, %r23;
                @%p1 bra KT_END;
                bar.sync 0;
                mov.u32 %r25, %r6;
            KL:
                setp.ge.u32 %p3, %r25, %r15;
                @%p3 bra KL_END;
                div.u32 %r26, %r25, %r4;
                rem.u32 %r27, %r25, %r4;
                add.u32 %r28, %r19, %r26;
                setp.lt.u32 %p4, %r28, %r3;
                mad.lo.u32 %r29, %r28, %r4, %r27;
                mul.wide.u32 %rd10, %r29, 4;
                add.u64 %rd11, %rd10, %rd2;
                add.u64 %rd12, %rd10, %rd3;
                mov.f32 %f1, 0f00000000;
                mov.f32 %f2, 0f00000000;
                @%p4 ld.global.f32 %f1, [%rd11];
                @%p4 ld.global.f32 %f2, [%rd12];
                mad.lo.u32 %r30, %r27, {{Stride}}, %r26;
                shl.b32 %r30, %r30, 2;
                add.u32 %r31, %r30, %r16;
                st.shared.f32 [%r31], %f1;
                add.u32 %r31, %r30, %r17;
                st.shared.f32 [%r31], %f2;
                add.u32 %r25, %r25, 128;
                bra KL;
            KL_END:
                bar.sync 0;
                add.u32 %r32, %r19, %r7;
                setp.lt.u32 %p5, %r32, %r3;
                shl.b32 %r34, %r7, 2;
            """);
        for (int i = 0; i < Rows; i++)
        {
            // Row r = block row + warp·8 + i: s = q_r · k_lane, dp = dO_r · v_lane (q, dO rows broadcast from global).
            s.AppendLine(CultureInfo.InvariantCulture, $$"""
                    mad.lo.u32 %r35, %r8, {{Rows}}, {{i}};
                    add.u32 %r35, %r35, %r13;
                    setp.lt.u32 %p6, %r35, %r1;
                    min.u32 %r36, %r35, %r21;
                    sub.u32 %r36, %r1, 1;
                    min.u32 %r36, %r35, %r36;
                    rem.u32 %r37, %r36, %r2;
                    mul.lo.u32 %r38, %r36, %r4;
                    mul.wide.u32 %rd13, %r38, 4;
                    add.u64 %rd14, %rd13, %rd1;
                    add.u64 %rd15, %rd13, %rd4;
                    mul.wide.u32 %rd16, %r36, 4;
                    add.u64 %rd17, %rd16, %rd5;
                    ld.global.f32 %f3, [%rd17];
                    add.u64 %rd17, %rd16, %rd6;
                    ld.global.f32 %f4, [%rd17];
                    mov.f32 %f5, 0f00000000;
                    mov.f32 %f6, 0f00000000;
                    add.u32 %r41, %r34, %r16;
                    add.u32 %r42, %r34, %r17;
                    mov.u32 %r43, 0;
                SQ{{i}}:
                    setp.ge.u32 %p7, %r43, %r4;
                    @%p7 bra SQ{{i}}_END;
                    ld.global.f32 %f7, [%rd14];
                    ld.shared.f32 %f8, [%r41];
                    fma.rn.f32 %f5, %f7, %f8, %f5;
                    ld.global.f32 %f9, [%rd15];
                    ld.shared.f32 %f10, [%r42];
                    fma.rn.f32 %f6, %f9, %f10, %f6;
                    add.u64 %rd14, %rd14, 4;
                    add.u64 %rd15, %rd15, 4;
                    add.u32 %r41, %r41, {{Stride * 4}};
                    add.u32 %r42, %r42, {{Stride * 4}};
                    add.u32 %r43, %r43, 1;
                    bra SQ{{i}};
                SQ{{i}}_END:
                    setp.le.u32 %p8, %r32, %r37;
                    and.pred %p8, %p8, %p5;
                    and.pred %p8, %p8, %p6;
                    sub.u32 %r5, %r37, %r32;
                    setp.lt.u32 %p14, %r5, %r9;
                    setp.eq.or.u32 %p14, %r9, 0, %p14;
                    and.pred %p8, %p8, %p14;
                    mul.f32 %f11, %f5, %f31;
                    {{SoftcapPtx("%f11", "%f30", "%p15", "%f26")}}
                    mov.f32 %f25, %f11;
                    sub.f32 %f11, %f11, %f3;
                    mul.f32 %f11, %f11, 0f3FB8AA3B;
                    ex2.approx.ftz.f32 %f11, %f11;
                    selp.f32 %f11, %f11, 0f00000000, %p8;
                    sub.f32 %f12, %f6, %f4;
                    mul.f32 %f12, %f11, %f12;
                    {{SoftcapSlopePtx("%f12", "%f25", "%f30", "%p15", "%f26")}}
                    mov.u32 %r44, 0;
                    mov.u32 %r45, %r34;
                    add.u32 %r45, %r45, %r16;
                    mul.lo.u32 %r46, %r7, {{Stride * 4}};
                    add.u32 %r46, %r46, %r16;
                PQ{{i}}:
                    setp.ge.u32 %p9, %r44, {{KT}};
                    @%p9 bra PQ{{i}}_END;
                    shfl.sync.idx.b32 %f13, %f12, %r44, 31, 0xffffffff;
                """);
            // A register per dimension slot, all four loaded before any is used (see attention_flash_f32's PV loop).
            for (int j = 0; j < 4; j++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"    @%dv{j} ld.shared.f32 %pq{j}, [%r46+{32 * Stride * 4 * j}];");
            }

            for (int j = 0; j < 4; j++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"    @%dv{j} fma.rn.f32 %gq{i * 4 + j}, %f13, %pq{j}, %gq{i * 4 + j};");
            }

            s.AppendLine(CultureInfo.InvariantCulture, $$"""
                    add.u32 %r46, %r46, 4;
                    add.u32 %r44, %r44, 1;
                    bra PQ{{i}};
                PQ{{i}}_END:
                """);
        }

        s.AppendLine(CultureInfo.InvariantCulture, $$"""
                add.u32 %r19, %r19, {{KT}};
                bra KT;
            KT_END:
            """);
        for (int i = 0; i < Rows; i++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $$"""
                    mad.lo.u32 %r35, %r8, {{Rows}}, {{i}};
                    add.u32 %r35, %r35, %r13;
                    setp.ge.u32 %p10, %r35, %r1;
                    @%p10 bra QW{{i}};
                    mad.lo.u32 %r38, %r35, %r4, %r7;
                    mul.wide.u32 %rd18, %r38, 4;
                    add.u64 %rd19, %rd18, %rd7;
                """);
            for (int j = 0; j < 4; j++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $$"""
                        @%dv{{j}} ld.global.f32 %f23, [%rd19+{{128 * j}}];
                        @%dv{{j}} fma.rn.f32 %f23, %gq{{i * 4 + j}}, %f31, %f23;
                        @%dv{{j}} st.global.f32 [%rd19+{{128 * j}}], %f23;
                    """);
            }

            s.AppendLine(CultureInfo.InvariantCulture, $"QW{i}:");
        }

        s.AppendLine("""
                ret;
            }
            """);
        sb.AppendLine(s.ToString());
    }

    // C[b] = op(A[b]) · op(B[b]) (+ beta · C) with register blocking: a block computes a tile × tile patch of C with
    // 256 threads, each an (per × per) patch, walking k eight at a time through shared memory (A stored k-major so a
    // thread's rows are contiguous; B likewise for its columns). Every output adds its k terms in ascending order with
    // fused multiply-adds, as the 16 × 16 kernel does, so results do not depend on which kernel ran.
    // Parameters as matmul_f32: a, b, c, m, n, k, transA, transB, beta, batch strides. Grid: x = ⌈n / tile⌉,
    // y = ⌈m / tile⌉, z = batch.
    private static void Gemm(StringBuilder sb, string name, int tile, int per)
    {
        const int K = 8;
        int log = (int)Math.Log2(tile), loads = tile * K / GemmThreads, threadsPerRow = tile / per;
        var s = new StringBuilder();
        s.AppendLine(CultureInfo.InvariantCulture, $$"""
            .visible .entry {{name}}(
                .param .u64 p_a, .param .u64 p_b, .param .u64 p_c,
                .param .u32 p_m, .param .u32 p_n, .param .u32 p_k, .param .u32 p_ta, .param .u32 p_tb, .param .f32 p_beta,
                .param .u64 p_sa, .param .u64 p_sb, .param .u64 p_sc
            )
            {
                .reg .pred %p<16>;
                .reg .f32 %acc<{{per * per}}>;
                .reg .f32 %fa<{{per}}>;
                .reg .f32 %fb<{{per}}>;
                .reg .f32 %f<8>;
                .reg .f32 %beta;
                .reg .b32 %r<48>;
                .reg .b64 %rd<32>;
                .shared .align 16 .f32 {{name}}_as[{{K * tile}}];
                .shared .align 16 .f32 {{name}}_bs[{{K * tile}}];
                ld.param.u64 %rd1, [p_a];
                ld.param.u64 %rd2, [p_b];
                ld.param.u64 %rd3, [p_c];
                cvta.to.global.u64 %rd1, %rd1;
                cvta.to.global.u64 %rd2, %rd2;
                cvta.to.global.u64 %rd3, %rd3;
                ld.param.u32 %r1, [p_m];
                ld.param.u32 %r2, [p_n];
                ld.param.u32 %r3, [p_k];
                ld.param.u32 %r4, [p_ta];
                ld.param.u32 %r5, [p_tb];
                ld.param.f32 %beta, [p_beta];
                ld.param.u64 %rd4, [p_sa];
                ld.param.u64 %rd5, [p_sb];
                ld.param.u64 %rd6, [p_sc];
                mov.u32 %r40, %ctaid.z;
                cvt.u64.u32 %rd7, %r40;
                mul.lo.u64 %rd8, %rd7, %rd4;
                shl.b64 %rd8, %rd8, 2;
                add.u64 %rd1, %rd1, %rd8;
                mul.lo.u64 %rd8, %rd7, %rd5;
                shl.b64 %rd8, %rd8, 2;
                add.u64 %rd2, %rd2, %rd8;
                mul.lo.u64 %rd8, %rd7, %rd6;
                shl.b64 %rd8, %rd8, 2;
                add.u64 %rd3, %rd3, %rd8;
                setp.ne.u32 %p1, %r4, 0;
                setp.ne.u32 %p2, %r5, 0;
                setp.ne.f32 %p7, %beta, 0f00000000;
                mov.u32 %r6, %tid.x;
                and.b32 %r7, %r6, {{threadsPerRow - 1}};
                shr.u32 %r8, %r6, {{(int)Math.Log2(threadsPerRow)}};
                mov.u32 %r9, %ctaid.y;
                shl.b32 %r9, %r9, {{log}};
                mov.u32 %r10, %ctaid.x;
                shl.b32 %r10, %r10, {{log}};
                mov.u32 %r12, {{name}}_as;
                mov.u32 %r13, {{name}}_bs;
                shl.b32 %r31, %r8, {{(int)Math.Log2(per * 4)}};
                add.u32 %r31, %r31, %r12;
                shl.b32 %r32, %r7, {{(int)Math.Log2(per * 4)}};
                add.u32 %r32, %r32, %r13;
            """);
        for (int i = 0; i < per * per; i++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"    mov.f32 %acc{i}, 0f00000000;");
        }

        s.AppendLine("""
                mov.u32 %r11, 0;
            KLOOP:
                setp.ge.u32 %p10, %r11, %r3;
                @%p10 bra KEND;
            """);
        for (int r = 0; r < loads; r++)
        {
            // A: element e of the tile; not transposed: (i = e / 8, kk = e % 8) with a[i, k] at i·K + k; transposed:
            // (kk = e / tile, i = e % tile) with a stored [K, m]. Stored in shared memory as as[kk, i].
            s.AppendLine(CultureInfo.InvariantCulture, $$"""
                    add.u32 %r20, %r6, {{GemmThreads * r}};
                    shr.u32 %r21, %r20, 3;
                    and.b32 %r22, %r20, 7;
                    shr.u32 %r23, %r20, {{log}};
                    and.b32 %r24, %r20, {{tile - 1}};
                    selp.b32 %r25, %r24, %r21, %p1;
                    selp.b32 %r26, %r23, %r22, %p1;
                    add.u32 %r27, %r9, %r25;
                    add.u32 %r28, %r11, %r26;
                    setp.lt.u32 %p3, %r27, %r1;
                    setp.lt.u32 %p4, %r28, %r3;
                    and.pred %p3, %p3, %p4;
                    mul.wide.u32 %rd10, %r27, %r3;
                    cvt.u64.u32 %rd11, %r28;
                    add.u64 %rd10, %rd10, %rd11;
                    mul.wide.u32 %rd12, %r28, %r1;
                    cvt.u64.u32 %rd13, %r27;
                    add.u64 %rd12, %rd12, %rd13;
                    selp.b64 %rd14, %rd12, %rd10, %p1;
                    shl.b64 %rd14, %rd14, 2;
                    add.u64 %rd14, %rd14, %rd1;
                    mov.f32 %f1, 0f00000000;
                    @%p3 ld.global.f32 %f1, [%rd14];
                    shl.b32 %r29, %r26, {{log}};
                    add.u32 %r29, %r29, %r25;
                    shl.b32 %r29, %r29, 2;
                    add.u32 %r29, %r29, %r12;
                    st.shared.f32 [%r29], %f1;
                """);
        }

        for (int r = 0; r < loads; r++)
        {
            // B: not transposed: (kk = e / tile, j = e % tile) with b[k, j] at k·n + j; transposed: (j = e / 8, kk = e % 8)
            // with b stored [n, K]. Stored as bs[kk, j].
            s.AppendLine(CultureInfo.InvariantCulture, $$"""
                    add.u32 %r20, %r6, {{GemmThreads * r}};
                    shr.u32 %r21, %r20, {{log}};
                    and.b32 %r22, %r20, {{tile - 1}};
                    shr.u32 %r23, %r20, 3;
                    and.b32 %r24, %r20, 7;
                    selp.b32 %r25, %r23, %r22, %p2;
                    selp.b32 %r26, %r24, %r21, %p2;
                    add.u32 %r27, %r10, %r25;
                    add.u32 %r28, %r11, %r26;
                    setp.lt.u32 %p3, %r27, %r2;
                    setp.lt.u32 %p4, %r28, %r3;
                    and.pred %p3, %p3, %p4;
                    mul.wide.u32 %rd10, %r28, %r2;
                    cvt.u64.u32 %rd11, %r27;
                    add.u64 %rd10, %rd10, %rd11;
                    mul.wide.u32 %rd12, %r27, %r3;
                    cvt.u64.u32 %rd13, %r28;
                    add.u64 %rd12, %rd12, %rd13;
                    selp.b64 %rd14, %rd12, %rd10, %p2;
                    shl.b64 %rd14, %rd14, 2;
                    add.u64 %rd14, %rd14, %rd2;
                    mov.f32 %f1, 0f00000000;
                    @%p3 ld.global.f32 %f1, [%rd14];
                    shl.b32 %r29, %r26, {{log}};
                    add.u32 %r29, %r29, %r25;
                    shl.b32 %r29, %r29, 2;
                    add.u32 %r29, %r29, %r13;
                    st.shared.f32 [%r29], %f1;
                """);
        }

        s.AppendLine("    bar.sync 0;");
        for (int kk = 0; kk < K; kk++)
        {
            for (int v = 0; v < per / 4; v++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"    ld.shared.v4.f32 {{%fa{4 * v}, %fa{4 * v + 1}, %fa{4 * v + 2}, %fa{4 * v + 3}}}, [%r31+{kk * tile * 4 + 16 * v}];");
                s.AppendLine(CultureInfo.InvariantCulture, $"    ld.shared.v4.f32 {{%fb{4 * v}, %fb{4 * v + 1}, %fb{4 * v + 2}, %fb{4 * v + 3}}}, [%r32+{kk * tile * 4 + 16 * v}];");
            }

            for (int i = 0; i < per; i++)
            {
                for (int j = 0; j < per; j++)
                {
                    s.AppendLine(CultureInfo.InvariantCulture, $"    fma.rn.f32 %acc{i * per + j}, %fa{i}, %fb{j}, %acc{i * per + j};");
                }
            }
        }

        s.AppendLine("""
                bar.sync 0;
                add.u32 %r11, %r11, 8;
                bra KLOOP;
            KEND:
            """);
        s.AppendLine(CultureInfo.InvariantCulture, $"""
                shl.b32 %r33, %r8, {(int)Math.Log2(per)};
                add.u32 %r33, %r33, %r9;
                shl.b32 %r34, %r7, {(int)Math.Log2(per)};
                add.u32 %r34, %r34, %r10;
            """);
        for (int i = 0; i < per; i++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"""
                    add.u32 %r35, %r33, {i};
                    setp.ge.u32 %p5, %r35, %r1;
                    @%p5 bra STORED;
                    mul.wide.u32 %rd20, %r35, %r2;
                    cvt.u64.u32 %rd21, %r34;
                    add.u64 %rd20, %rd20, %rd21;
                    shl.b64 %rd20, %rd20, 2;
                    add.u64 %rd20, %rd20, %rd3;
                """);
            for (int j = 0; j < per; j++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"""
                        add.u32 %r36, %r34, {j};
                        setp.lt.u32 %p6, %r36, %r2;
                        and.pred %p8, %p6, %p7;
                        @%p8 ld.global.f32 %f2, [%rd20+{4 * j}];
                        @%p8 fma.rn.f32 %acc{i * per + j}, %f2, %beta, %acc{i * per + j};
                        @%p6 st.global.f32 [%rd20+{4 * j}], %acc{i * per + j};
                    """);
            }
        }

        s.AppendLine("""
            STORED:
                ret;
            }
            """);
        sb.AppendLine(s.ToString());
    }

    // Attention of one query row over the filled part of a key/value cache (see Backend.AttentionDecode), from its
    // window's start with a window (%r28; the splits share the window's positions) and with soft-capped scores with a
    // cap (%p0 in the loop). One block
    // per row; warp w takes positions w, w + 8, … two a turn (every key and value load of both issued before any is used),
    // with the lanes splitting the head dimension (lane + 32·i), keeping a running maximum, softmax sum and weighted value
    // sum (online softmax: a turn's two scores at once, the first's terms added before the second's). The warps' partial
    // results are then
    // combined in shared memory: part[w] = (max, sum, acc[256]).
    // Block y of n takes ⌈length / n⌉ positions, at least `minchunk` (measured per shape: with a short filled length the
    // blocks beyond it find nothing to read and only add an empty part, so a short cache runs on fewer blocks than the
    // split count recorded for a full one).
    // rows (attention_rows_f32, a float32 cache): rows of different lengths decoded together (Backend.AttentionRows): row i
    // of head h also starts no earlier than starts[(h / hpr) · steps + i % steps], the start of its sequence; a row left
    // with no position (padding) writes zeros from its first block and returns before any barrier (the whole block alike).
    // quantDigits (attention_decode_quant_f32, quant2: 1 or 2): each output of a row also rounded to int8 as the described
    // lane's DescribedQuant rounds x (WarpRounding: the outputs [rows · dim] read as x [p_wrows, p_wk], dim a multiple of
    // 32, so a warp's dimensions are one block of 32), as it is written (the one split's, or the merge's), for the product
    // after it where one asks for them with their target (CudaBackend.LaunchDecode's `written`).
    private static void AttentionDecode(StringBuilder sb, bool rows = false, int quantDigits = 0)
    {
        const int Stride = (2 + DecodeMaxDim) * 4;
        const string stride = "%s_dim";
        const string laneOffset = "mov.u64 %rd7, %rd8;";
        const int step = 128;

        // Element i of this lane (dimension lane + 32·i) of the cached row at %rd{base}, as a float in %{kind}f{i}: a
        // register per element and per row kind (k keys, v values), so the 8 loads of a
        // position are in flight together (one register written under each element's predicate made every load wait
        // for the previous element's fma).
        string Load(int i, string baseRegister, char kind) => string.Create(CultureInfo.InvariantCulture, $"@%p{1 + i} ld.global.f32 %{kind}f{i}, [{baseRegister}+{step * i}];");

        // The same of the warp's second position of a turn (%kg, %vg).
        string LoadNext(int i, string baseRegister, char kind) => string.Create(CultureInfo.InvariantCulture, $"@%p{1 + i} ld.global.f32 %{kind}g{i}, [{baseRegister}+{step * i}];");
        const string registers = "    .reg .f32 %kf<8>;\n    .reg .f32 %vf<8>;\n    .reg .f32 %kg<8>;\n    .reg .f32 %vg<8>;";

        // The merge's reads of splits %r8 .. %r8 + 3 (those below the split count %r23; part rows %rd2 bytes apart from %rd3,
        // %rd10 - %rd12 the next three): each one's float at `offset` (-1: the dimension's value, at %rd4) into reg0 .. reg3,
        // `init` where there is none, all four issued before any is used.
        static string MergeLoads(string reg, int offset, string init = NegInf)
        {
            var s = new StringBuilder();
            string[] at = ["%rd3", "%rd10", "%rd11", "%rd12"];
            for (int u = 0; u < 4; u++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"add.u32 %r30, %r8, {u};");
                s.AppendLine(CultureInfo.InvariantCulture, $"setp.lt.u32 %p{3 + u}, %r30, %r23;");
                if (u > 0)
                {
                    s.AppendLine(CultureInfo.InvariantCulture, $"add.u64 {at[u]}, {at[u - 1]}, %rd2;");
                }

                s.AppendLine(CultureInfo.InvariantCulture, $"mov.f32 {reg}{u}, {init};");
                if (offset < 0)
                {
                    s.AppendLine(CultureInfo.InvariantCulture, $"add.u64 %rd5, {at[u]}, %rd4;");
                    s.AppendLine(CultureInfo.InvariantCulture, $"@%p{3 + u} ld.global.cg.f32 {reg}{u}, [%rd5];");
                }
                else
                {
                    s.AppendLine(CultureInfo.InvariantCulture, $"@%p{3 + u} ld.global.cg.f32 {reg}{u}, [{at[u]}+{offset}];");
                }
            }

            return s.ToString();
        }

        // The four splits merged into the running (maximum %f1, sum %f3, dimension's value %f5) in split order: M' =
        // max(M, max_j), the sums scaled by e^(M - M') and the split's by e^(max_j - M') (a split past the count, or
        // empty, -inf: nothing; split 0 is never empty, so M is finite after it).
        static string MergeOnline()
        {
            var s = new StringBuilder();
            for (int u = 0; u < 4; u++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"max.f32 %f4, %f1, %kf{u};");
                s.AppendLine("sub.f32 %f2, %f1, %f4;");
                s.AppendLine(CultureInfo.InvariantCulture, $"mul.f32 %f2, %f2, {Log2E};");
                s.AppendLine("ex2.approx.ftz.f32 %f2, %f2;");
                s.AppendLine(CultureInfo.InvariantCulture, $"sub.f32 %f6, %kf{u}, %f4;");
                s.AppendLine(CultureInfo.InvariantCulture, $"mul.f32 %f6, %f6, {Log2E};");
                s.AppendLine("ex2.approx.ftz.f32 %f6, %f6;");
                s.AppendLine(CultureInfo.InvariantCulture, $"setp.eq.f32 %p7, %kf{u}, {NegInf};");
                s.AppendLine("@%p7 mov.f32 %f2, 0f3F800000;");
                s.AppendLine("@%p7 mov.f32 %f6, 0f00000000;");
                s.AppendLine("mul.f32 %f3, %f3, %f2;");
                s.AppendLine(CultureInfo.InvariantCulture, $"fma.rn.f32 %f3, %kg{u}, %f6, %f3;");
                s.AppendLine("mul.f32 %f5, %f5, %f2;");
                s.AppendLine(CultureInfo.InvariantCulture, $"fma.rn.f32 %f5, %vf{u}, %f6, %f5;");
                s.AppendLine("@!%p7 mov.f32 %f1, %f4;");
            }

            return s.ToString();
        }

        var b = new StringBuilder();
        b.AppendLine($$"""
            div.u32 %r7, %row, %s_rph;
            rem.u32 %r8, %row, %s_rph;
            rem.u32 %r9, %r8, %s_steps;
            ld.global.f32 %f1, [%b_pos];
            cvt.rzi.u32.f32 %r10, %f1;
            add.u32 %r10, %r10, %r9;
            sub.u32 %r11, %s_cap, 1;
            min.u32 %r10, %r10, %r11;
            add.u32 %r10, %r10, 1;
            {{WindowStartPtx("%r28", "%r10", "%s_window", "%p0")}}
            {{(rows ? RowStartPtx : "")}}
            mov.u32 %r22, %ctaid.y;
            mov.u32 %r23, %nctaid.y;
            add.u32 %r24, %r10, %r23;
            sub.u32 %r24, %r24, %r28;
            sub.u32 %r24, %r24, 1;
            div.u32 %r24, %r24, %r23;
            max.u32 %r24, %r24, %s_minchunk;
            mad.lo.u32 %r25, %r22, %r24, %r28;
            add.u32 %r26, %r25, %r24;
            min.u32 %r10, %r26, %r10;
            mul.lo.u32 %r12, %row, %s_dim;
            mul.wide.u32 %rd1, %r12, 4;
            add.u64 %rd2, %b_q, %rd1;
            add.u64 %rd3, %b_y, %rd1;
            mul.lo.u32 %r13, %r7, %s_cap;
            mul.wide.u32 %rd4, %r13, {{stride}};
            shl.b64 %rd4, %rd4, 2;
            add.u64 %rd5, %b_keys, %rd4;
            add.u64 %rd6, %b_values, %rd4;
            mul.wide.u32 %rd8, %lane, 4;
            add.u64 %rd9, %rd2, %rd8;
            {{laneOffset}}
            """);
        for (int i = 0; i < 8; i++)
        {
            b.AppendLine(CultureInfo.InvariantCulture, $"""
                add.u32 %r14, %lane, {32 * i};
                setp.lt.u32 %p{1 + i}, %r14, %s_dim;
                mov.f32 %f{10 + i}, {Zero};
                @%p{1 + i} ld.global.f32 %f{10 + i}, [%rd9+{128 * i}];
                mov.f32 %f{22 + i}, {Zero};
                """);
        }

        b.AppendLine($"""
            mov.f32 %f20, {NegInf};
            mov.f32 %f21, {Zero};
            add.u32 %r15, %r25, %warp;
            setp.gt.f32 %p0, %s_softcap, {Zero};
            DL:
            setp.ge.u32 %p9, %r15, %r10;
            @%p9 bra DL_END;
            mul.wide.u32 %rd10, %r15, {stride};
            shl.b64 %rd10, %rd10, 2;
            add.u64 %rd10, %rd10, %rd7;
            add.u64 %rd11, %rd5, %rd10;
            add.u64 %rd12, %rd6, %rd10;
            add.u32 %r29, %r15, %nwarps;
            setp.lt.u32 %p16, %r29, %r10;
            mul.wide.u32 %rd14, %r29, {stride};
            shl.b64 %rd14, %rd14, 2;
            add.u64 %rd14, %rd14, %rd7;
            add.u64 %rd13, %rd5, %rd14;
            add.u64 %rd14, %rd6, %rd14;
            selp.b64 %rd13, %rd13, %rd11, %p16;
            selp.b64 %rd14, %rd14, %rd12, %p16;
            mov.f32 %f2, {Zero};
            mov.f32 %f19, {Zero};
            """);

        // The warp's next two positions (the second, past the chunk, reads the first's row and counts as -inf): every key
        // and value load of both issued before any is used.
        for (int i = 0; i < 8; i++)
        {
            b.AppendLine(Load(i, "%rd11", 'k'));
            b.AppendLine(LoadNext(i, "%rd13", 'k'));
        }

        for (int i = 0; i < 8; i++)
        {
            b.AppendLine(Load(i, "%rd12", 'v'));
            b.AppendLine(LoadNext(i, "%rd14", 'v'));
        }

        for (int i = 0; i < 8; i++)
        {
            b.AppendLine(CultureInfo.InvariantCulture, $"@%p{1 + i} fma.rn.f32 %f2, %f{10 + i}, %kf{i}, %f2;");
            b.AppendLine(CultureInfo.InvariantCulture, $"@%p{1 + i} fma.rn.f32 %f19, %f{10 + i}, %kg{i}, %f19;");
        }

        foreach (int offset in new[] { 16, 8, 4, 2, 1 })
        {
            b.AppendLine(CultureInfo.InvariantCulture, $"shfl.sync.bfly.b32 %f3, %f2, {offset}, 31, 0xffffffff;");
            b.AppendLine(CultureInfo.InvariantCulture, $"shfl.sync.bfly.b32 %f0, %f19, {offset}, 31, 0xffffffff;");
            b.AppendLine("add.f32 %f2, %f2, %f3;");
            b.AppendLine("add.f32 %f19, %f19, %f0;");
        }

        // Both scores into the running maximum and sums at once: m' = max(m, s, s2), the sums and the values' scaled by
        // e^(m - m') and each position's e^(s - m') added, the first's before the second's.
        b.AppendLine($"""
            mul.f32 %f2, %f2, %s_scale;
            mul.f32 %f19, %f19, %s_scale;
            {SoftcapPtx("%f2", "%s_softcap", "%p0", "%f18")}
            {SoftcapPtx("%f19", "%s_softcap", "%p0", "%f18")}
            @!%p16 mov.f32 %f19, {NegInf};
            max.f32 %f4, %f20, %f2;
            max.f32 %f4, %f4, %f19;
            sub.f32 %f5, %f20, %f4;
            mul.f32 %f5, %f5, {Log2E};
            ex2.approx.ftz.f32 %f5, %f5;
            sub.f32 %f6, %f2, %f4;
            mul.f32 %f6, %f6, {Log2E};
            ex2.approx.ftz.f32 %f6, %f6;
            sub.f32 %f31, %f19, %f4;
            mul.f32 %f31, %f31, {Log2E};
            ex2.approx.ftz.f32 %f31, %f31;
            fma.rn.f32 %f21, %f21, %f5, %f6;
            add.f32 %f21, %f21, %f31;
            """);
        for (int i = 0; i < 8; i++)
        {
            b.AppendLine(CultureInfo.InvariantCulture, $"mul.f32 %f{22 + i}, %f{22 + i}, %f5;");
            b.AppendLine(CultureInfo.InvariantCulture, $"@%p{1 + i} fma.rn.f32 %f{22 + i}, %f6, %vf{i}, %f{22 + i};");
            b.AppendLine(CultureInfo.InvariantCulture, $"@%p{1 + i} fma.rn.f32 %f{22 + i}, %f31, %vg{i}, %f{22 + i};");
        }

        b.AppendLine(CultureInfo.InvariantCulture, $"""
            mov.f32 %f20, %f4;
            add.u32 %r15, %r29, %nwarps;
            bra DL;
            DL_END:
            mul.lo.u32 %r16, %warp, {Stride};
            add.u32 %r16, %r16, %spart;
            setp.eq.u32 %p10, %lane, 0;
            @%p10 st.shared.f32 [%r16], %f20;
            @%p10 st.shared.f32 [%r16+4], %f21;
            shl.b32 %r17, %lane, 2;
            add.u32 %r17, %r17, %r16;
            """);
        for (int i = 0; i < 8; i++)
        {
            b.AppendLine(CultureInfo.InvariantCulture, $"@%p{1 + i} st.shared.f32 [%r17+{8 + 128 * i}], %f{22 + i};");
        }

        b.AppendLine(CultureInfo.InvariantCulture, $"""
            bar.sync 0;
            mov.f32 %f7, {NegInf};
            mov.u32 %r18, 0;
            CM:
            setp.ge.u32 %p11, %r18, %nwarps;
            @%p11 bra CM_END;
            mul.lo.u32 %r19, %r18, {Stride};
            add.u32 %r19, %r19, %spart;
            ld.shared.f32 %f8, [%r19];
            max.f32 %f7, %f7, %f8;
            add.u32 %r18, %r18, 1;
            bra CM;
            CM_END:
            mov.f32 %f28, %f7;
            setp.eq.f32 %p13, %f7, {NegInf};
            @%p13 mov.f32 %f7, {Zero};
            mov.f32 %f9, {Zero};
            mov.u32 %r18, 0;
            CL:
            setp.ge.u32 %p11, %r18, %nwarps;
            @%p11 bra CL_END;
            mul.lo.u32 %r19, %r18, {Stride};
            add.u32 %r19, %r19, %spart;
            ld.shared.f32 %f8, [%r19];
            sub.f32 %f8, %f8, %f7;
            mul.f32 %f8, %f8, {Log2E};
            ex2.approx.ftz.f32 %f8, %f8;
            ld.shared.f32 %f31, [%r19+4];
            fma.rn.f32 %f9, %f31, %f8, %f9;
            add.u32 %r18, %r18, 1;
            bra CL;
            CL_END:
            setp.gt.u32 %p14, %r23, 1;
            mad.lo.u32 %r26, %row, %r23, %r22;
            add.u32 %r27, %s_dim, 2;
            mul.lo.u32 %r26, %r26, %r27;
            mul.wide.u32 %rd10, %r26, 4;
            add.u64 %rd10, %rd10, %b_part;
            setp.eq.u32 %p15, %tx, 0;
            and.pred %p15, %p15, %p14;
            @%p15 st.global.f32 [%rd10], %f28;
            @%p15 st.global.f32 [%rd10+4], %f9;
            @!%p14 rcp.rn.f32 %f9, %f9;
            @%p14 mov.f32 %f9, 0f3F800000;
            mov.u32 %r20, %tx;
            CO:
            setp.ge.u32 %p12, %r20, %s_dim;
            @%p12 bra CO_END;
            mov.f32 %f30, {Zero};
            mov.u32 %r18, 0;
            COW:
            setp.ge.u32 %p11, %r18, %nwarps;
            @%p11 bra COW_END;
            mul.lo.u32 %r19, %r18, {Stride};
            add.u32 %r19, %r19, %spart;
            ld.shared.f32 %f8, [%r19];
            sub.f32 %f8, %f8, %f7;
            mul.f32 %f8, %f8, {Log2E};
            ex2.approx.ftz.f32 %f8, %f8;
            shl.b32 %r21, %r20, 2;
            add.u32 %r21, %r21, %r19;
            ld.shared.f32 %f31, [%r21+8];
            fma.rn.f32 %f30, %f31, %f8, %f30;
            add.u32 %r18, %r18, 1;
            bra COW;
            COW_END:
            mul.f32 %f30, %f30, %f9;
            mul.wide.u32 %rd13, %r20, 4;
            @%p14 add.u64 %rd13, %rd13, %rd10;
            @%p14 add.u64 %rd13, %rd13, 8;
            @!%p14 add.u64 %rd13, %rd13, %rd3;
            st.global.f32 [%rd13], %f30;
            {(quantDigits == 0 ? "" : "@%p14 bra CO_ROUNDED;" + NewLine + "mad.lo.u32 %wqr11, %row, %s_dim, %r20;" + NewLine + WarpRounding("%f30", "%wqr11", quantDigits, "QCO") + "CO_ROUNDED:")}
            add.u32 %r20, %r20, %nt;
            bra CO;
            CO_END:
            """);

        // With several splits, the last block of this row to finish (counted per row, reset afterwards) merges the
        // splits' partial results: part[row, split] = (max, sum, acc[dim]) over its chunk of cached positions (max -inf
        // when empty); y[row] = Σ acc·e^(max - M) / Σ sum·e^(max - M), M the largest max: one pass over the splits in
        // split order (each dimension's thread four splits' parts at a time, their loads issued together), the running
        // maximum, sum and value rescaled as each split comes. Same launch, same order of sums.
        b.AppendLine($"""
            @!%p14 bra DONE;
            membar.gl;
            bar.sync 0;
            mul.wide.u32 %rd1, %row, 4;
            add.u64 %rd1, %rd1, %b_counters;
            setp.eq.u32 %p15, %tx, 0;
            mov.u32 %r5, 0;
            @%p15 atom.global.add.u32 %r5, [%rd1], 1;
            sub.u32 %r6, %r23, 1;
            setp.eq.u32 %p1, %r5, %r6;
            selp.u32 %r7, 1, 0, %p1;
            @%p15 st.shared.u32 [%sbi], %r7;
            bar.sync 0;
            ld.shared.u32 %r7, [%sbi];
            setp.eq.u32 %p1, %r7, 0;
            @%p1 bra DONE;
            membar.gl;
            @%p15 st.global.u32 [%rd1], 0;
            mul.lo.u32 %r5, %row, %r23;
            add.u32 %r6, %s_dim, 2;
            mul.lo.u32 %r7, %r5, %r6;
            mul.wide.u32 %rd1, %r7, 4;
            add.u64 %rd1, %rd1, %b_part;
            mul.wide.u32 %rd2, %r6, 4;
            mul.lo.u32 %r10, %row, %s_dim;
            mul.wide.u32 %rd6, %r10, 4;
            add.u64 %rd6, %rd6, %b_y;
            mov.u32 %r9, %tx;
            FD:
            setp.ge.u32 %p2, %r9, %s_dim;
            @%p2 bra FD_END;
            mov.f32 %f1, {NegInf};
            mov.f32 %f3, {Zero};
            mov.f32 %f5, {Zero};
            mov.u32 %r8, 0;
            mov.u64 %rd3, %rd1;
            mul.wide.u32 %rd4, %r9, 4;
            add.u64 %rd4, %rd4, 8;
            FL:
            setp.ge.u32 %p1, %r8, %r23;
            @%p1 bra FL_END;
            {MergeLoads("%kf", 0)}
            {MergeLoads("%kg", 4, Zero)}
            {MergeLoads("%vf", -1, Zero)}
            {MergeOnline()}
            add.u64 %rd3, %rd12, %rd2;
            add.u32 %r8, %r8, 4;
            bra FL;
            FL_END:
            rcp.rn.f32 %f3, %f3;
            mul.f32 %f5, %f5, %f3;
            mul.wide.u32 %rd7, %r9, 4;
            add.u64 %rd7, %rd7, %rd6;
            st.global.f32 [%rd7], %f5;
            {(quantDigits == 0 ? "" : "mad.lo.u32 %wqr11, %row, %s_dim, %r9;" + NewLine + WarpRounding("%f5", "%wqr11", quantDigits, "QFD"))}
            add.u32 %r9, %r9, %nt;
            bra FD;
            FD_END:
            """);
        if (rows)
        {
            RowBlock(sb, "attention_rows_f32", ["q", "keys", "values", "pos", "y", "part", "counters", "starts"],
                [("u32", "rph"), ("u32", "steps"), ("u32", "cap"), ("u32", "dim"), ("f32", "scale"), ("u32", "minchunk"), ("u32", "window"), ("f32", "softcap"),
                    ("u32", "hpr")],
                b.ToString(), sharedFloats: RowThreads / 32 * (2 + DecodeMaxDim), registers: registers);
        }
        else if (quantDigits > 0)
        {
            RowBlock(sb, quantDigits == 1 ? "attention_decode_quant_f32" : "attention_decode_quant2_f32", ["q", "keys", "values", "pos", "y", "part", "counters", .. WarpRoundingPointers],
                [("u32", "rph"), ("u32", "steps"), ("u32", "cap"), ("u32", "dim"), ("f32", "scale"), ("u32", "minchunk"), ("u32", "window"), ("f32", "softcap"), .. WarpRoundingScalars],
                b.ToString(), sharedFloats: RowThreads / 32 * (2 + DecodeMaxDim), registers: registers + NewLine + WarpRoundingRegisters);
        }
        else
        {
            RowBlock(sb, "attention_decode_f32", ["q", "keys", "values", "pos", "y", "part", "counters"],
                [("u32", "rph"), ("u32", "steps"), ("u32", "cap"), ("u32", "dim"), ("f32", "scale"), ("u32", "minchunk"), ("u32", "window"), ("f32", "softcap")],
                b.ToString(), sharedFloats: RowThreads / 32 * (2 + DecodeMaxDim), registers: registers);

        }
    }

    // A line break inside an interpolated kernel text.
    private const string NewLine = "\n";

    // attention_rows_f32: the row's own start (%r22 from starts[(head / hpr) · steps + step])
    // raises its first position (%r28); with none left, block 0 of the row writes its zeros and every block returns.
    private const string RowStartPtx = """
        div.u32 %r22, %r7, %s_hpr;
        mad.lo.u32 %r22, %r22, %s_steps, %r9;
        mul.wide.u32 %rd13, %r22, 4;
        add.u64 %rd13, %rd13, %b_starts;
        ld.global.f32 %f1, [%rd13];
        cvt.rzi.u32.f32 %r22, %f1;
        max.u32 %r28, %r28, %r22;
        setp.lt.u32 %p9, %r28, %r10;
        @%p9 bra ROWS_KEYS;
        mov.u32 %r22, %ctaid.y;
        setp.ne.u32 %p9, %r22, 0;
        @%p9 bra DONE;
        mul.lo.u32 %r22, %row, %s_dim;
        mul.wide.u32 %rd13, %r22, 4;
        add.u64 %rd13, %rd13, %b_y;
        mov.u32 %r22, %tx;
        ROWS_ZERO:
        setp.ge.u32 %p9, %r22, %s_dim;
        @%p9 bra DONE;
        mul.wide.u32 %rd12, %r22, 4;
        add.u64 %rd12, %rd12, %rd13;
        st.global.f32 [%rd12], 0f00000000;
        add.u32 %r22, %r22, %nt;
        bra ROWS_ZERO;
        ROWS_KEYS:
        """;

    /// <summary>Threads of a <c>gemv_nn_f32</c> block: 32 columns × 32 slices of k.</summary>
    public const int GemvThreads = 1024;

    // c[b][r, j] = Σ_k a[b][r, k] · w[b][k, j] (+ beta · c), 8 rows a block. Block: 32 columns × 32 slices of k (slice s
    // takes k = s, s + 32, …, four at a time so several loads are in flight); each thread keeps 8 row sums, the slices
    // are added in shared memory and warp r writes row r. Grid: x = ⌈n / 32⌉, y = ⌈m / 8⌉ (rows 8·y on: each group reads
    // w again, from cache), z = batch. Reads of w are coalesced. A row's sum does not depend on m.
    //
    // gemv_multi_f32: up to three products sharing the input a [m, k] (the query/key/value or gate/up projections):
    // y_j = a · w_j (+ bias_j) with w_j [k, n_j]; grid y selects j (blocks beyond n_j return at once).
    private static void GemvNN(StringBuilder sb, bool multi = false)
    {
        var s = new StringBuilder();
        if (multi)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $$"""
                .visible .entry gemv_multi_f32(
                    .param .u64 p_a, .param .u32 p_m, .param .u32 p_k,
                    .param .u64 p_w0, .param .u64 p_bias0, .param .u64 p_y0, .param .u32 p_n0,
                    .param .u64 p_w1, .param .u64 p_bias1, .param .u64 p_y1, .param .u32 p_n1,
                    .param .u64 p_w2, .param .u64 p_bias2, .param .u64 p_y2, .param .u32 p_n2
                )
                .maxntid {{GemvThreads}}, 1, 1
                {
                    .reg .pred %p<16>;
                    .reg .f32 %f<32>;
                    .reg .f32 %a<{{GemvRows}}>;
                    .reg .b32 %r<24>;
                    .reg .b64 %rd<24>;
                    .reg .b64 %w<3>;
                    .reg .b64 %bias<3>;
                    .reg .b64 %y<3>;
                    .reg .b32 %nn<3>;
                    .shared .align 4 .f32 gemv_multi_part[8192];
                    ld.param.u64 %rd1, [p_a];
                    cvta.to.global.u64 %rd1, %rd1;
                    ld.param.u32 %r1, [p_m];
                    ld.param.u32 %r3, [p_k];
                """);
            for (int j = 0; j < 3; j++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"""
                        ld.param.u64 %w{j}, [p_w{j}];
                        ld.param.u64 %bias{j}, [p_bias{j}];
                        ld.param.u64 %y{j}, [p_y{j}];
                        ld.param.u32 %nn{j}, [p_n{j}];
                    """);
            }

            // Select this block's matrix; the bias pointer stays 0 when the layer has none.
            s.AppendLine("""
                    mov.u32 %r4, %ctaid.y;
                    setp.eq.u32 %p13, %r4, 1;
                    setp.eq.u32 %p14, %r4, 2;
                    selp.b64 %rd2, %w1, %w0, %p13;
                    selp.b64 %rd2, %w2, %rd2, %p14;
                    selp.b64 %rd15, %bias1, %bias0, %p13;
                    selp.b64 %rd15, %bias2, %rd15, %p14;
                    selp.b64 %rd3, %y1, %y0, %p13;
                    selp.b64 %rd3, %y2, %rd3, %p14;
                    selp.b32 %r2, %nn1, %nn0, %p13;
                    selp.b32 %r2, %nn2, %r2, %p14;
                    mov.u32 %r8, %ctaid.x;
                    shl.b32 %r8, %r8, 5;
                    setp.ge.u32 %p15, %r8, %r2;
                    @%p15 bra DONE;
                    cvta.to.global.u64 %rd2, %rd2;
                    cvta.to.global.u64 %rd3, %rd3;
                    setp.ne.u64 %p13, %rd15, 0;
                    @%p13 cvta.to.global.u64 %rd15, %rd15;
                    mov.f32 %f20, 0f00000000;
                    mov.u32 %r5, %tid.x;
                    and.b32 %r6, %r5, 31;
                    shr.u32 %r7, %r5, 5;
                    add.u32 %r8, %r8, %r6;
                    setp.lt.u32 %p9, %r8, %r2;
                    mul.wide.u32 %rd12, %r3, 4;
                    mul.wide.u32 %rd14, %r2, 128;
                    cvt.u64.u32 %rd10, %r8;
                """);
        }
        else
        {
            s.AppendLine(CultureInfo.InvariantCulture, $$"""
                .visible .entry gemv_nn_f32(
                    .param .u64 p_a, .param .u64 p_b, .param .u64 p_c,
                    .param .u32 p_m, .param .u32 p_n, .param .u32 p_k, .param .f32 p_beta,
                    .param .u64 p_sa, .param .u64 p_sb, .param .u64 p_sc
                )
                .maxntid {{GemvThreads}}, 1, 1
                {
                    .reg .pred %p<16>;
                    .reg .f32 %f<32>;
                    .reg .f32 %a<{{GemvRows}}>;
                    .reg .b32 %r<24>;
                    .reg .b64 %rd<24>;
                    .shared .align 4 .f32 gemv_nn_part[8192];
                    ld.param.u64 %rd1, [p_a];
                    ld.param.u64 %rd2, [p_b];
                    ld.param.u64 %rd3, [p_c];
                    cvta.to.global.u64 %rd1, %rd1;
                    cvta.to.global.u64 %rd2, %rd2;
                    cvta.to.global.u64 %rd3, %rd3;
                    ld.param.u32 %r1, [p_m];
                    ld.param.u32 %r2, [p_n];
                    ld.param.u32 %r3, [p_k];
                    ld.param.f32 %f20, [p_beta];
                    ld.param.u64 %rd4, [p_sa];
                    ld.param.u64 %rd5, [p_sb];
                    ld.param.u64 %rd6, [p_sc];
                    mov.u32 %r4, %ctaid.z;
                    cvt.u64.u32 %rd7, %r4;
                    mul.lo.u64 %rd8, %rd7, %rd4;
                    shl.b64 %rd8, %rd8, 2;
                    add.u64 %rd1, %rd1, %rd8;
                    mul.lo.u64 %rd8, %rd7, %rd5;
                    shl.b64 %rd8, %rd8, 2;
                    add.u64 %rd2, %rd2, %rd8;
                    mul.lo.u64 %rd8, %rd7, %rd6;
                    shl.b64 %rd8, %rd8, 2;
                    add.u64 %rd3, %rd3, %rd8;
                    mov.u32 %r4, %ctaid.y;
                    shl.b32 %r4, %r4, 3;
                    sub.u32 %r1, %r1, %r4;
                    min.u32 %r1, %r1, 8;
                    mul.wide.u32 %rd8, %r4, %r3;
                    shl.b64 %rd8, %rd8, 2;
                    add.u64 %rd1, %rd1, %rd8;
                    mul.wide.u32 %rd8, %r4, %r2;
                    shl.b64 %rd8, %rd8, 2;
                    add.u64 %rd3, %rd3, %rd8;
                    mov.u32 %r5, %tid.x;
                    and.b32 %r6, %r5, 31;
                    shr.u32 %r7, %r5, 5;
                    mov.u32 %r8, %ctaid.x;
                    shl.b32 %r8, %r8, 5;
                    add.u32 %r8, %r8, %r6;
                    setp.lt.u32 %p9, %r8, %r2;
                    mul.wide.u32 %rd12, %r3, 4;
                    mul.wide.u32 %rd14, %r2, 128;
                    cvt.u64.u32 %rd10, %r8;
                """);
        }

        for (int r = 0; r < GemvRows; r++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"    mov.f32 %f{r}, 0f00000000;");
            s.AppendLine(CultureInfo.InvariantCulture, $"    setp.lt.u32 %p{r}, {r}, %r1;");
        }

        // Four k at a time: kk, kk + 32, kk + 64, kk + 96 while kk + 96 < k.
        s.AppendLine("""
                mov.u32 %r9, %r7;
            K4:
                add.u32 %r14, %r9, 96;
                setp.ge.u32 %p10, %r14, %r3;
                @%p10 bra K1;
                mul.wide.u32 %rd9, %r9, %r2;
                add.u64 %rd9, %rd9, %rd10;
                shl.b64 %rd9, %rd9, 2;
                add.u64 %rd9, %rd9, %rd2;
                mov.f32 %f8, 0f00000000;
                mov.f32 %f10, 0f00000000;
                mov.f32 %f11, 0f00000000;
                mov.f32 %f12, 0f00000000;
                @%p9 ld.global.f32 %f8, [%rd9];
                add.u64 %rd9, %rd9, %rd14;
                @%p9 ld.global.f32 %f10, [%rd9];
                add.u64 %rd9, %rd9, %rd14;
                @%p9 ld.global.f32 %f11, [%rd9];
                add.u64 %rd9, %rd9, %rd14;
                @%p9 ld.global.f32 %f12, [%rd9];
                mul.wide.u32 %rd11, %r9, 4;
                add.u64 %rd11, %rd11, %rd1;
            """);
        for (int r = 0; r < GemvRows; r++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"""
                    @!%p{r} bra K4_ROWS_DONE;
                    ld.global.f32 %f13, [%rd11];
                    ld.global.f32 %f14, [%rd11+128];
                    ld.global.f32 %f15, [%rd11+256];
                    ld.global.f32 %f16, [%rd11+384];
                    fma.rn.f32 %f{r}, %f13, %f8, %f{r};
                    fma.rn.f32 %f{r}, %f14, %f10, %f{r};
                    fma.rn.f32 %f{r}, %f15, %f11, %f{r};
                    fma.rn.f32 %f{r}, %f16, %f12, %f{r};
                    add.u64 %rd11, %rd11, %rd12;
                """);
        }

        s.AppendLine("""
            K4_ROWS_DONE:
                add.u32 %r9, %r9, 128;
                bra K4;
            K1:
                setp.ge.u32 %p10, %r9, %r3;
                @%p10 bra KEND;
                mov.f32 %f8, 0f00000000;
                mul.wide.u32 %rd9, %r9, %r2;
                add.u64 %rd9, %rd9, %rd10;
                shl.b64 %rd9, %rd9, 2;
                add.u64 %rd9, %rd9, %rd2;
                @%p9 ld.global.f32 %f8, [%rd9];
                mul.wide.u32 %rd11, %r9, 4;
                add.u64 %rd11, %rd11, %rd1;
            """);
        // Every row's value in a register of its own, all loaded before any is used (one register written under the rows'
        // predicates made each load wait for the previous row's fma); each row adds its terms in the same order.
        for (int r = 0; r < GemvRows; r++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"    @%p{r} ld.global.f32 %a{r}, [%rd11];");
            s.AppendLine("    add.u64 %rd11, %rd11, %rd12;");
        }

        for (int r = 0; r < GemvRows; r++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"    @%p{r} fma.rn.f32 %f{r}, %a{r}, %f8, %f{r};");
        }

        // part[slice][row][lane]: slice stride 1024 bytes, row stride 128 bytes.
        string part = multi ? "gemv_multi_part" : "gemv_nn_part";
        s.AppendLine($$"""
                add.u32 %r9, %r9, 32;
                bra K1;
            KEND:
                mov.u32 %r10, {{part}};
                shl.b32 %r11, %r7, 10;
                shl.b32 %r12, %r6, 2;
                add.u32 %r11, %r11, %r12;
                add.u32 %r11, %r11, %r10;
            """);
        for (int r = 0; r < GemvRows; r++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"    st.shared.f32 [%r11+{r * 128}], %f{r};");
        }

        s.AppendLine("""
                bar.sync 0;
                setp.ge.u32 %p11, %r7, %r1;
                @%p11 bra DONE;
                @!%p9 bra DONE;
                shl.b32 %r13, %r7, 7;
                add.u32 %r13, %r13, %r12;
                add.u32 %r13, %r13, %r10;
                mov.f32 %f17, 0f00000000;
            """);
        for (int slice = 0; slice < 32; slice++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"    ld.shared.f32 %f18, [%r13+{slice * 1024}];");
            s.AppendLine("    add.f32 %f17, %f17, %f18;");
        }

        s.AppendLine("""
                mul.wide.u32 %rd13, %r7, %r2;
                add.u64 %rd13, %rd13, %rd10;
                shl.b64 %rd13, %rd13, 2;
                add.u64 %rd13, %rd13, %rd3;
                setp.eq.f32 %p12, %f20, 0f00000000;
                @%p12 bra STORE;
                ld.global.f32 %f19, [%rd13];
                fma.rn.f32 %f17, %f19, %f20, %f17;
            STORE:
            """);
        if (multi)
        {
            s.AppendLine("""
                    setp.ne.u64 %p13, %rd15, 0;
                    @!%p13 bra NO_BIAS;
                    mul.wide.u32 %rd16, %r8, 4;
                    add.u64 %rd16, %rd16, %rd15;
                    ld.global.f32 %f19, [%rd16];
                    add.f32 %f17, %f17, %f19;
                NO_BIAS:
                """);
        }

        s.AppendLine("""
                st.global.f32 [%rd13], %f17;
            DONE:
                ret;
            }
            """);
        sb.AppendLine(s.ToString());
    }

    // c[b][r, j] = Σ_k a[b][r, k] · w[b][j, k] (+ beta · c), w given as [n, k] (a product with a transposed matrix,
    // such as queries times keys), 8 rows a block. One warp per column: lanes stride over k (coalesced), then a warp
    // reduction per row. Grid: x = ⌈n / 8⌉ (8 warps per block), y = ⌈m / 8⌉ (rows 8·y on), z = batch.
    private static void GemvNT(StringBuilder sb)
    {
        var s = new StringBuilder();
        s.AppendLine("""
            .visible .entry gemv_nt_f32(
                .param .u64 p_a, .param .u64 p_b, .param .u64 p_c,
                .param .u32 p_m, .param .u32 p_n, .param .u32 p_k, .param .f32 p_beta,
                .param .u64 p_sa, .param .u64 p_sb, .param .u64 p_sc
            )
            {
                .reg .pred %p<16>;
                .reg .f32 %f<24>;
                .reg .f32 %a<16>;
                .reg .f32 %w<2>;
                .reg .b32 %r<24>;
                .reg .b64 %rd<24>;
                ld.param.u64 %rd1, [p_a];
                ld.param.u64 %rd2, [p_b];
                ld.param.u64 %rd3, [p_c];
                cvta.to.global.u64 %rd1, %rd1;
                cvta.to.global.u64 %rd2, %rd2;
                cvta.to.global.u64 %rd3, %rd3;
                ld.param.u32 %r1, [p_m];
                ld.param.u32 %r2, [p_n];
                ld.param.u32 %r3, [p_k];
                ld.param.f32 %f20, [p_beta];
                ld.param.u64 %rd4, [p_sa];
                ld.param.u64 %rd5, [p_sb];
                ld.param.u64 %rd6, [p_sc];
                mov.u32 %r4, %ctaid.z;
                cvt.u64.u32 %rd7, %r4;
                mul.lo.u64 %rd8, %rd7, %rd4;
                shl.b64 %rd8, %rd8, 2;
                add.u64 %rd1, %rd1, %rd8;
                mul.lo.u64 %rd8, %rd7, %rd5;
                shl.b64 %rd8, %rd8, 2;
                add.u64 %rd2, %rd2, %rd8;
                mul.lo.u64 %rd8, %rd7, %rd6;
                shl.b64 %rd8, %rd8, 2;
                add.u64 %rd3, %rd3, %rd8;
                mov.u32 %r4, %ctaid.y;
                shl.b32 %r4, %r4, 3;
                sub.u32 %r1, %r1, %r4;
                min.u32 %r1, %r1, 8;
                mul.wide.u32 %rd8, %r4, %r3;
                shl.b64 %rd8, %rd8, 2;
                add.u64 %rd1, %rd1, %rd8;
                mul.wide.u32 %rd8, %r4, %r2;
                shl.b64 %rd8, %rd8, 2;
                add.u64 %rd3, %rd3, %rd8;
                mov.u32 %r5, %tid.x;
                and.b32 %r6, %r5, 31;
                shr.u32 %r7, %r5, 5;
                mov.u32 %r8, %ctaid.x;
                shl.b32 %r8, %r8, 3;
                add.u32 %r8, %r8, %r7;
                setp.ge.u32 %p9, %r8, %r2;
                @%p9 bra DONE;
                mul.wide.u32 %rd9, %r8, %r3;
                shl.b64 %rd9, %rd9, 2;
                add.u64 %rd9, %rd9, %rd2;
            """);
        for (int r = 0; r < GemvRows; r++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"    mov.f32 %f{r}, 0f00000000;");
            s.AppendLine(CultureInfo.InvariantCulture, $"    setp.lt.u32 %p{r}, {r}, %r1;");
        }

        // Two k a lane at a time (kk and kk + 32 while kk + 32 < k), then one: every row's value in a register of its own,
        // so all the loads of a pass are in flight together (with one register shared by the rows and written under their
        // predicates, each load waited for the previous row's fma). Each row adds its terms in k order either way.
        s.AppendLine("""
                mov.u32 %r9, %r6;
                mul.wide.u32 %rd12, %r3, 4;
            K2:
                add.u32 %r14, %r9, 32;
                setp.ge.u32 %p10, %r14, %r3;
                @%p10 bra KLOOP;
                mul.wide.u32 %rd10, %r9, 4;
                add.u64 %rd11, %rd10, %rd9;
                ld.global.f32 %w0, [%rd11];
                ld.global.f32 %w1, [%rd11+128];
                add.u64 %rd11, %rd10, %rd1;
            """);
        for (int r = 0; r < GemvRows; r++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"    @%p{r} ld.global.f32 %a{2 * r}, [%rd11];");
            s.AppendLine(CultureInfo.InvariantCulture, $"    @%p{r} ld.global.f32 %a{2 * r + 1}, [%rd11+128];");
            s.AppendLine("    add.u64 %rd11, %rd11, %rd12;");
        }

        for (int r = 0; r < GemvRows; r++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"    @%p{r} fma.rn.f32 %f{r}, %a{2 * r}, %w0, %f{r};");
            s.AppendLine(CultureInfo.InvariantCulture, $"    @%p{r} fma.rn.f32 %f{r}, %a{2 * r + 1}, %w1, %f{r};");
        }

        s.AppendLine("""
                add.u32 %r9, %r9, 64;
                bra K2;
            KLOOP:
                setp.ge.u32 %p10, %r9, %r3;
                @%p10 bra KEND;
                mul.wide.u32 %rd10, %r9, 4;
                add.u64 %rd11, %rd10, %rd9;
                ld.global.f32 %f8, [%rd11];
                add.u64 %rd11, %rd10, %rd1;
            """);
        for (int r = 0; r < GemvRows; r++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"    @%p{r} ld.global.f32 %a{r}, [%rd11];");
            s.AppendLine("    add.u64 %rd11, %rd11, %rd12;");
        }

        for (int r = 0; r < GemvRows; r++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"    @%p{r} fma.rn.f32 %f{r}, %a{r}, %f8, %f{r};");
        }

        s.AppendLine("""
                add.u32 %r9, %r9, 32;
                bra KLOOP;
            KEND:
            """);
        for (int r = 0; r < GemvRows; r++)
        {
            foreach (int offset in new[] { 16, 8, 4, 2, 1 })
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"    shfl.sync.bfly.b32 %f9, %f{r}, {offset}, 31, 0xffffffff;");
                s.AppendLine(CultureInfo.InvariantCulture, $"    add.f32 %f{r}, %f{r}, %f9;");
            }
        }

        s.AppendLine("""
                setp.ne.u32 %p11, %r6, 0;
                @%p11 bra DONE;
                setp.ne.f32 %p12, %f20, 0f00000000;
                cvt.u64.u32 %rd13, %r8;
                shl.b64 %rd13, %rd13, 2;
                add.u64 %rd13, %rd13, %rd3;
                mul.wide.u32 %rd14, %r2, 4;
            """);
        for (int r = 0; r < GemvRows; r++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"""
                    @!%p{r} bra DONE;
                    @%p12 ld.global.f32 %f10, [%rd13];
                    @%p12 fma.rn.f32 %f{r}, %f10, %f20, %f{r};
                    st.global.f32 [%rd13], %f{r};
                    add.u64 %rd13, %rd13, %rd14;
                """);
        }

        s.AppendLine("""
            DONE:
                ret;
            }
            """);
        sb.AppendLine(s.ToString());
    }
}
