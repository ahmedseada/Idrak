// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Numerics;
using System.Text;

namespace Idrak.Gpu.Cuda;

// Attention over a float16 key/value cache read as stored, for every even head size a class takes, and the cache's write
// for any head size: the generic float16 span module of a class D (128, 256, 512 or 1024; a module of its own, built and
// loaded the first time a head size of the class needs it, judged by the shared memory the device reports).
//
// - attention_spans_hg_d{D}: the 16-bit form of attention_spans_f32 (PtxKernels.Spans.cs) for head sizes up to D: a block
//   of 4 warps takes 4R query rows of one head (R = 1024 / D rows a warp, so a lane holds R · D / 32 = 32 outputs at every
//   class) and walks the keys in tiles of 32 positions. Each tile's keys come as the cache's 16-bit words and are staged
//   as those words, transposed (Kᵀ [D][32] halves); lane p scores position p against the warp's R rows (each value
//   widened in a register as the product takes it); then the same space holds the tile's values as stored (V [32][D]
//   halves) and the lanes split the head dimension (lane + 32j) to add Σ_p weight_p · v_p, each value widened in a
//   register. The scores are scaled, soft-capped, an additive bias added where one is given, then the online softmax;
//   the ranges, the bias and the parameters are attention_spans_h_d{D}'s (SpanHalfParameters, SpanHalfRange,
//   SpanHalfBias): the tables of ranges, or causal from the position with its window. A row whose range is empty gets
//   zeros. Grid: x = ⌈rows / 4R⌉, y = heads. Shared memory: Q [4R][D] floats (16 KB) and the tile's 64 · D bytes.
// - kv_write_h: keys and values [heads, steps, dim] rounded once to float16 into the caches [heads, cap, dim / 2 words]
//   at slots pos + s (as the lanes' kv_write_h_d{dim}, the pairs a row given): thread i a pair of values.
internal static partial class PtxKernels
{
    /// <summary>The largest head size the generic float16 span kernel takes (its largest class).</summary>
    public const int SpanHalfGenericMaxDim = 1024;

    /// <summary>The classes of the generic float16 span kernel: 128 · 2^k up to <see cref="SpanHalfGenericMaxDim"/>.</summary>
    public const int SpanHalfGenericClasses = 4;

    /// <summary>The name of the float16 cache's write for any head size (in every generic float16 span module).</summary>
    public const string HalfWriteAnyName = "kv_write_h";

    /// <summary>Parameters <see cref="HalfWriteAnyName"/> declares.</summary>
    public const int HalfWriteAnyParameterCount = 10;

    /// <summary>
    /// The class of head size <paramref name="dim"/> for the generic float16 span kernel (the smallest of 128, 256, 512,
    /// 1024 that holds it), or 0 when the kernel does not take it (odd: a float16 cache holds two values to an element; or
    /// past the largest class).
    /// </summary>
    public static int SpanHalfGenericDim(int dim) =>
        dim > 0 && dim % 2 == 0 && dim <= SpanHalfGenericMaxDim ? Math.Max(128, (int)BitOperations.RoundUpToPowerOf2((uint)dim)) : 0;

    /// <summary>The slot of class <paramref name="d"/> among the <see cref="SpanHalfGenericClasses"/> (log2 of d / 128).</summary>
    public static int SpanHalfGenericSlot(int d) => BitOperations.Log2((uint)d / 128);

    /// <summary>Query rows a block of the generic float16 span kernel of class <paramref name="d"/> takes (4 warps of 1024 / d rows).</summary>
    public static int SpanHalfGenericRows(int d) => 4 * (1024 / d);

    /// <summary>Dynamic shared memory of the generic float16 span kernel of class <paramref name="d"/> (bytes): Q and a tile's keys, then values.</summary>
    public static int SpanHalfGenericShared(int d) => 4 * SpanHalfGenericRows(d) * d + 2 * 32 * d;

    /// <summary>The generic float16 span kernel's name for class <paramref name="d"/>.</summary>
    public static string SpanHalfGenericName(int d) => string.Create(CultureInfo.InvariantCulture, $"attention_spans_hg_d{d}");

    /// <summary>
    /// The generic float16 span module of class <paramref name="d"/> (PTX 6.0, sm_50): <see cref="SpanHalfGenericName"/>
    /// (<see cref="SpanHalfParameterCount"/> parameters) and <see cref="HalfWriteAnyName"/> (<see cref="HalfWriteAnyParameterCount"/>).
    /// </summary>
    public static (string Name, string Source) SpanHalfGenericModule(PtxHeader header, int d)
    {
        var (name, _, source) = Module(header, string.Create(CultureInfo.InvariantCulture, $"attention spans f16 generic d{d}"), [SpanHalfGenericName(d), HalfWriteAnyName], sb =>
        {
            SpanHalfGeneric(sb, d);
            HalfWriteAny(sb);
        }, version: "6.0", target: "sm_50");
        return (name, source);
    }

    // `named` and `brain`: the same kernel over rows of bfloat16 values (PtxKernels.SpansStored.cs), each 16-bit word
    // widened as bfloat16's (its bits the high half of a float32's) where float16's is converted.
    private static void SpanHalfGeneric(StringBuilder sb, int d, string? named = null, bool brain = false)
    {
        int r = 1024 / d, j = d / 32, block = 4 * r;
        string name = named ?? SpanHalfGenericName(d);
        var s = new StringBuilder();
        s.AppendLine(CultureInfo.InvariantCulture, $$"""
            .extern .shared .align 16 .b8 {{name}}_smem[];
            .visible .entry {{name}}(
                {{SpanHalfParameters}}
            )
            {{EntryOpen()}}
                .reg .pred %p<16>;
                .reg .b32 %lo<{{r}}>;
                .reg .b32 %hi<{{r}}>;
                .reg .b32 %from, %to, %bs, %be;
                .reg .f32 %softcap, %captmp;
                .reg .pred %capped;
                .reg .f32 %o<{{r * j}}>;
                .reg .f32 %m<{{r}}>;
                .reg .f32 %l<{{r}}>;
                .reg .f32 %s<{{r}}>;
                .reg .f32 %f<24>;
                .reg .b32 %r<64>;
                .reg .b64 %rd<24>;
                .reg .pred %dv<{{j}}>;
                .reg .b16 %hv<{{j}}>;
                .reg .f32 %pv<{{j}}>;
            {{SpanHalfDeclarations(r)}}
                ld.param.u64 %rd1, [p_q];
                ld.param.u64 %rd2, [p_k];
                ld.param.u64 %rd3, [p_v];
                ld.param.u64 %rd4, [p_st];
                ld.param.u64 %rd5, [p_en];
                ld.param.u64 %rd6, [p_y];
                ld.param.u64 %rd7, [p_pos];
                cvta.to.global.u64 %rd1, %rd1;
                cvta.to.global.u64 %rd2, %rd2;
                cvta.to.global.u64 %rd3, %rd3;
                cvta.to.global.u64 %rd6, %rd6;
                ld.param.u32 %r1, [p_rows];
                ld.param.u32 %r3, [p_keys];
                ld.param.u32 %r4, [p_dim];
                ld.param.f32 %f15, [p_scale];
                ld.param.f32 %softcap, [p_softcap];
            {{SpanHalfRegisters("%r3", "%f2")}}
                setp.gt.f32 %capped, %softcap, 0f00000000;
                mov.u32 %r6, %tid.x;
                and.b32 %r7, %r6, 31;
                shr.u32 %r8, %r6, 5;
                mov.u32 %r9, %ctaid.x;
                mul.lo.u32 %r9, %r9, {{block}};
                mov.u32 %r10, %ctaid.y;
                mul.lo.u32 %r11, %r10, %r1;
                ld.param.u32 %r2, [p_group];
                div.u32 %r12, %r10, %r2;
                mul.lo.u32 %r12, %r12, %r3;
                ld.param.u32 %r2, [p_hpt];
                div.u32 %r13, %r10, %r2;
                mul.lo.u32 %r13, %r13, %r1;
                mul.wide.u32 %rd8, %r11, %r4;
                shl.b64 %rd8, %rd8, 2;
                add.u64 %rd10, %rd1, %rd8;
                add.u64 %rd11, %rd6, %rd8;
                mul.wide.u32 %rd8, %r12, %r4;
                shl.b64 %rd8, %rd8, 1;
                add.u64 %rd13, %rd2, %rd8;
                add.u64 %rd14, %rd3, %rd8;
                mov.u32 %r30, {{name}}_smem;
                add.u32 %r31, %r30, {{4 * block * d}};
                shr.u32 %r32, %r4, 1;
                shl.b32 %r33, %r32, 5;
                mul.lo.u32 %r34, %r4, {{block}};
            """);

        // The block's queries: Q[r, d] for rows row0 + r (zeros past the head's rows).
        s.AppendLine(CultureInfo.InvariantCulture, $$"""
                mov.u32 %r14, %r6;
            QL:
                setp.ge.u32 %p1, %r14, %r34;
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
                mad.lo.u32 %r19, %r15, {{d}}, %r16;
                shl.b32 %r19, %r19, 2;
                add.u32 %r19, %r19, %r30;
                st.shared.f32 [%r19], %f2;
                add.u32 %r14, %r14, 128;
                bra QL;
            QL_END:
            """);

        // The warp's rows: their ranges, bias rows, running maxima, sums and outputs.
        for (int i = 0; i < r; i++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"""
                    mad.lo.u32 %r21, %r8, {r}, {i};
                    add.u32 %r21, %r21, %r9;
                {SpanHalfRange("%r21", string.Create(CultureInfo.InvariantCulture, $"%lo{i}"), string.Create(CultureInfo.InvariantCulture, $"%hi{i}"), "%r1", "%r3", "%r13",
                    "%rd4", "%rd5", "%r22", "%rd15", "%rd16", "%f2", "%f3", "%p2")}
                {SpanHalfBiasRow(string.Create(CultureInfo.InvariantCulture, $"%brow{i}"), "%r21", "%r11", "%r22")}
                    mov.f32 %m{i}, 0fFF800000;
                    mov.f32 %l{i}, 0f00000000;
                """);
            for (int c = 0; c < j; c++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"    mov.f32 %o{i * j + c}, 0f00000000;");
            }
        }

        // The block's keys: lane l reads row row0 + l's range (lanes past the block's rows none); the warp takes the
        // smallest start and largest end of the non-empty ones (an empty range counts as [keyRows, 0)).
        s.AppendLine(CultureInfo.InvariantCulture, $"""
                setp.lt.u32 %p3, %r7, {block};
                add.u32 %r21, %r9, %r7;
                selp.b32 %r21, %r21, %r1, %p3;
            {SpanHalfRange("%r21", "%bs", "%be", "%r1", "%r3", "%r13", "%rd4", "%rd5", "%r22", "%rd15", "%rd16", "%f2", "%f3", "%p2")}
                setp.gt.u32 %p3, %be, %bs;
                selp.b32 %from, %bs, %r3, %p3;
                selp.b32 %to, %be, 0, %p3;
            """);
        foreach (int offset in new[] { 16, 8, 4, 2, 1 })
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"    shfl.sync.bfly.b32 %r22, %from, {offset}, 31, 0xffffffff;");
            s.AppendLine("    min.u32 %from, %from, %r22;");
            s.AppendLine(CultureInfo.InvariantCulture, $"    shfl.sync.bfly.b32 %r22, %to, {offset}, 31, 0xffffffff;");
            s.AppendLine("    max.u32 %to, %to, %r22;");
        }

        for (int c = 0; c < j; c++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"    add.u32 %r38, %r7, {32 * c};");
            s.AppendLine(CultureInfo.InvariantCulture, $"    setp.lt.u32 %dv{c}, %r38, %r4;");
        }

        // A tile: Kᵀ as the cache's 16-bit words (thread t the word w = t / 32 of key c = t % 32: its two values to
        // Kᵀ[2w][c] and Kᵀ[2w + 1][c]; zeros past the block's keys), then the scores, lane p position p.
        s.AppendLine(CultureInfo.InvariantCulture, $$"""
                mov.u32 %r39, %from;
            TILE:
                setp.ge.u32 %p4, %r39, %to;
                @%p4 bra TILE_END;
                bar.sync 0;
                mov.u32 %r14, %r6;
            KL:
                setp.ge.u32 %p1, %r14, %r33;
                @%p1 bra KL_END;
                and.b32 %r15, %r14, 31;
                shr.u32 %r16, %r14, 5;
                add.u32 %r17, %r39, %r15;
                setp.lt.u32 %p2, %r17, %to;
                shl.b32 %r19, %r16, 1;
                mad.lo.u32 %r18, %r17, %r4, %r19;
                mul.wide.u32 %rd15, %r18, 2;
                add.u64 %rd15, %rd15, %rd13;
                mov.b32 %w0, 0;
                @%p2 ld.global.b32 %w0, [%rd15];
                mov.b32 {%hh0, %hh1}, %w0;
                shl.b32 %r19, %r16, 7;
                shl.b32 %r20, %r15, 1;
                add.u32 %r19, %r19, %r20;
                add.u32 %r19, %r19, %r31;
                st.shared.b16 [%r19], %hh0;
                st.shared.b16 [%r19+64], %hh1;
                add.u32 %r14, %r14, 128;
                bra KL;
            KL_END:
                bar.sync 0;
            """);
        for (int i = 0; i < r; i++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"    mov.f32 %s{i}, 0f00000000;");
        }

        s.AppendLine(CultureInfo.InvariantCulture, $$"""
                shl.b32 %r40, %r7, 1;
                add.u32 %r40, %r40, %r31;
                mul.lo.u32 %r42, %r8, {{4 * r * d}};
                add.u32 %r42, %r42, %r30;
                mov.u32 %r44, 0;
            DOT:
                setp.ge.u32 %p5, %r44, %r4;
                @%p5 bra DOT_END;
                ld.shared.b16 %hh0, [%r40];
            {{Widen16("%f4", "%hh0", "%r50", brain, "")}}
            """);
        for (int i = 0; i < r; i++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"    ld.shared.f32 %f5, [%r42+{i * d * 4}];");
            s.AppendLine(CultureInfo.InvariantCulture, $"    fma.rn.f32 %s{i}, %f5, %f4, %s{i};");
        }

        // Then V as the cache's 16-bit words over Kᵀ's space (thread t the word w = t % (dim / 2) of key c = t / (dim / 2):
        // coalesced reads, consecutive writes; zeros past the block's keys).
        s.AppendLine(CultureInfo.InvariantCulture, $$"""
                add.u32 %r40, %r40, 64;
                add.u32 %r42, %r42, 4;
                add.u32 %r44, %r44, 1;
                bra DOT;
            DOT_END:
                bar.sync 0;
                mov.u32 %r14, %r6;
            VL:
                setp.ge.u32 %p1, %r14, %r33;
                @%p1 bra VL_END;
                div.u32 %r15, %r14, %r32;
                rem.u32 %r16, %r14, %r32;
                add.u32 %r17, %r39, %r15;
                setp.lt.u32 %p2, %r17, %to;
                shl.b32 %r19, %r16, 1;
                mad.lo.u32 %r18, %r17, %r4, %r19;
                mul.wide.u32 %rd15, %r18, 2;
                add.u64 %rd15, %rd15, %rd14;
                mov.b32 %w0, 0;
                @%p2 ld.global.b32 %w0, [%rd15];
                mad.lo.u32 %r20, %r15, {{d}}, %r19;
                shl.b32 %r20, %r20, 1;
                add.u32 %r20, %r20, %r31;
                st.shared.b32 [%r20], %w0;
                add.u32 %r14, %r14, 128;
                bra VL;
            VL_END:
                bar.sync 0;
                add.u32 %r45, %r39, %r7;
                shl.b32 %r46, %r7, 1;
                add.u32 %r46, %r46, %r31;
            """);
        for (int i = 0; i < r; i++)
        {
            // Scale, cap, bias and mask by the row's range, then the online softmax update for row i and its weighted
            // values (each value's word widened in a register as the product takes it).
            string score = string.Create(CultureInfo.InvariantCulture, $"%s{i}");
            s.AppendLine(CultureInfo.InvariantCulture, $"""
                    setp.lt.u32 %p6, %r45, %hi{i};
                    setp.ge.and.u32 %p6, %r45, %lo{i}, %p6;
                    mul.f32 {score}, {score}, %f15;
                    {SoftcapPtx(score, "%softcap", "%capped", "%captmp")}
                {SpanHalfBias(score, string.Create(CultureInfo.InvariantCulture, $"%brow{i}"), "%r45", "%p6", "%rd16", "%f16")}
                    selp.f32 {score}, {score}, 0fFF800000, %p6;
                    mov.f32 %f6, {score};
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
                    @%p7 mov.f32 %f10, 0f3F800000;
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
            for (int c = 0; c < j; c++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"    mul.f32 %o{i * j + c}, %o{i * j + c}, %f10;");
            }

            s.AppendLine("    mov.u32 %r47, %r46;");
            s.AppendLine("    mov.u32 %r20, 0;");
            s.AppendLine(CultureInfo.InvariantCulture, $"SPV{i}:");
            s.AppendLine("    setp.ge.u32 %p8, %r20, 32;");
            s.AppendLine(CultureInfo.InvariantCulture, $"    @%p8 bra SPV{i}_END;");
            s.AppendLine("    shfl.sync.idx.b32 %f13, %f11, %r20, 31, 0xffffffff;");
            // A register per dimension slot, all loaded before any is used (as attention_spans_f32's PV loop).
            for (int c = 0; c < j; c++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"    @%dv{c} ld.shared.b16 %hv{c}, [%r47+{64 * c}];");
            }

            for (int c = 0; c < j; c++)
            {
                s.AppendLine(Widen16(string.Create(CultureInfo.InvariantCulture, $"%pv{c}"), string.Create(CultureInfo.InvariantCulture, $"%hv{c}"), "%r50", brain,
                    string.Create(CultureInfo.InvariantCulture, $"@%dv{c} ")));
                s.AppendLine(CultureInfo.InvariantCulture, $"    @%dv{c} fma.rn.f32 %o{i * j + c}, %f13, %pv{c}, %o{i * j + c};");
            }

            s.AppendLine(CultureInfo.InvariantCulture, $"    add.u32 %r47, %r47, {2 * d};");
            s.AppendLine("    add.u32 %r20, %r20, 1;");
            s.AppendLine(CultureInfo.InvariantCulture, $"    bra SPV{i};");
            s.AppendLine(CultureInfo.InvariantCulture, $"SPV{i}_END:");
        }

        s.AppendLine("""
                add.u32 %r39, %r39, 32;
                bra TILE;
            TILE_END:
            """);
        for (int i = 0; i < r; i++)
        {
            // o /= l (zeros when the row saw nothing). Rows past the head's rows are not written.
            s.AppendLine(CultureInfo.InvariantCulture, $"""
                    mad.lo.u32 %r21, %r8, {r}, {i};
                    add.u32 %r21, %r21, %r9;
                    setp.ge.u32 %p9, %r21, %r1;
                    @%p9 bra SWRITTEN{i};
                    setp.gt.f32 %p11, %l{i}, 0f00000000;
                    rcp.rn.f32 %f13, %l{i};
                    selp.f32 %f13, %f13, 0f00000000, %p11;
                    mul.lo.u32 %r22, %r21, %r4;
                    add.u32 %r22, %r22, %r7;
                    mul.wide.u32 %rd18, %r22, 4;
                    add.u64 %rd18, %rd18, %rd11;
                """);
            for (int c = 0; c < j; c++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"    mul.f32 %f14, %o{i * j + c}, %f13;");
                s.AppendLine(CultureInfo.InvariantCulture, $"    @%dv{c} st.global.f32 [%rd18+{128 * c}], %f14;");
            }

            s.AppendLine(CultureInfo.InvariantCulture, $"SWRITTEN{i}:");
        }

        s.AppendLine("""
                ret;
            }
            """);
        sb.AppendLine(s.ToString());
    }

    // A 16-bit word `h` as a float32 `f`: float16's conversion, or bfloat16's (its bits the high half of the float32's;
    // through `t`), each line under `guard` (a predicate prefix, or "").
    private static string Widen16(string f, string h, string t, bool brain, string guard) => brain
        ? $"    {guard}cvt.u32.u16 {t}, {h};\n    {guard}shl.b32 {t}, {t}, 16;\n    {guard}mov.b32 {f}, {t};"
        : $"    {guard}cvt.f32.f16 {f}, {h};";

    // A float32's bits `x` rounded to bfloat16's in the low half of `y` (the high half zero): to nearest, a tie to the
    // even code, an infinity kept, a NaN bfloat16's quiet NaN of its sign, as the type's own writer rounds. Uses t, u, p.
    private static string BrainRound(string x, string y, string t, string u, string p) =>
        $"    and.b32 {t}, {x}, 2147483647;\n    setp.gt.u32 {p}, {t}, 2139095040;\n    shr.u32 {u}, {x}, 16;\n    and.b32 {u}, {u}, 1;\n"
        + $"    add.u32 {u}, {u}, 32767;\n    add.u32 {y}, {x}, {u};\n    shr.u32 {y}, {y}, 16;\n    shr.u32 {u}, {x}, 16;\n    and.b32 {u}, {u}, 32768;\n"
        + $"    or.b32 {u}, {u}, 32704;\n    selp.b32 {y}, {u}, {y}, {p};";

    // The pair %f1, %f2 rounded to float16 into %r13 (the first in the low half).
    private static string HalfPair() => "    cvt.rn.f16.f32 %h0, %f1;\n    cvt.rn.f16.f32 %h1, %f2;\n    mov.b32 %r13, {%h0, %h1};";

    // The pair %f1, %f2 rounded to bfloat16 into %r13 (the first in the low half).
    private static string BrainPair() => "    mov.b32 %r16, %f1;\n" + BrainRound("%r16", "%r18", "%r20", "%r21", "%p3") + "\n    mov.b32 %r22, %f2;\n"
        + BrainRound("%r22", "%r24", "%r20", "%r21", "%p3") + "\n    shl.b32 %r24, %r24, 16;\n    or.b32 %r13, %r18, %r24;";

    // kv_write_h: keys and values [heads, steps, dim] (float32) rounded to float16 into the caches [heads, cap, pairs
    // words] at slots pos + s (past the capacity: not written): thread i a pair of values, the keys' pairs first, then the
    // values' (n = 2 · heads · steps · pairs). `named` and `brain`: the same into rows of bfloat16 values.
    private static void HalfWriteAny(StringBuilder sb, string? named = null, bool brain = false) => sb.AppendLine($$"""
        .visible .entry {{named ?? HalfWriteAnyName}}(
            .param .u64 p_keys, .param .u64 p_values, .param .u64 p_ckeys, .param .u64 p_cvalues, .param .u64 p_pos,
            .param .u32 p_heads, .param .u32 p_steps, .param .u32 p_cap, .param .u32 p_pairs, .param .u32 p_n
        )
        {{EntryOpen()}}
            .reg .pred %p<4>;
            .reg .b32 %r<{{(brain ? 32 : 20)}}>;
            .reg .b64 %rd<8>;
            .reg .f32 %f<4>;
            .reg .b16 %h<2>;
            ld.param.u64 %rd1, [p_keys];
            ld.param.u64 %rd2, [p_values];
            ld.param.u64 %rd3, [p_ckeys];
            ld.param.u64 %rd4, [p_cvalues];
            ld.param.u64 %rd5, [p_pos];
            cvta.to.global.u64 %rd1, %rd1;
            cvta.to.global.u64 %rd2, %rd2;
            cvta.to.global.u64 %rd3, %rd3;
            cvta.to.global.u64 %rd4, %rd4;
            cvta.to.global.u64 %rd5, %rd5;
            ld.param.u32 %r1, [p_steps];
            ld.param.u32 %r2, [p_cap];
            ld.param.u32 %r15, [p_pairs];
            ld.param.u32 %r3, [p_n];
            mov.u32 %r4, %ctaid.x;
            mov.u32 %r5, %ntid.x;
            mov.u32 %r6, %tid.x;
            mad.lo.u32 %r4, %r4, %r5, %r6;
            setp.ge.u32 %p0, %r4, %r3;
            @%p0 bra DONE;
            shr.u32 %r7, %r3, 1;
            setp.ge.u32 %p1, %r4, %r7;
            @%p1 sub.u32 %r4, %r4, %r7;
            selp.b64 %rd6, %rd2, %rd1, %p1;
            selp.b64 %rd7, %rd4, %rd3, %p1;
            rem.u32 %r8, %r4, %r15;
            div.u32 %r9, %r4, %r15;
            rem.u32 %r10, %r9, %r1;
            div.u32 %r11, %r9, %r1;
            ld.global.f32 %f0, [%rd5];
            cvt.rzi.u32.f32 %r12, %f0;
            add.u32 %r12, %r12, %r10;
            setp.ge.u32 %p2, %r12, %r2;
            @%p2 bra DONE;
            mul.wide.u32 %rd1, %r4, 8;
            add.u64 %rd1, %rd1, %rd6;
            ld.global.v2.f32 {%f1, %f2}, [%rd1];
        {{(brain ? BrainPair() : HalfPair())}}
            mad.lo.u32 %r14, %r11, %r2, %r12;
            mad.lo.u32 %r14, %r14, %r15, %r8;
            mul.wide.u32 %rd2, %r14, 4;
            add.u64 %rd2, %rd2, %rd7;
            st.global.b32 [%rd2], %r13;
        DONE:
            ret;
        }
        """);
}
