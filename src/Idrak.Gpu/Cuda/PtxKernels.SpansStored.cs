// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Numerics;
using System.Text;

namespace Idrak.Gpu.Cuda;

// Attention over a key/value cache of stored rows (KeyValueLayouts.Stored) read as stored, and the cache's write: a module
// per class D of head size (128, 256, 512 or 1024, as the generic float16 span module) and per way the rows are read,
// told from the row type's description alone:
//
// - Words16: rows of 16-bit floats (float16's, or bfloat16's: its bits a float32's high half). The generic float16 span
//   kernel (PtxKernels.SpansHalf.cs) with each word widened as the type's, and its write rounding each pair once.
// - Codes8: rows of signed 8-bit codes after their float32 scale (int8's row, RowScale: 4 + dim bytes a row). The kernel
//   of the generic float16 span kernel's shape (a block of 4 warps of R = 1024 / D query rows, keys in tiles of 32): each
//   tile's codes staged as stored bytes (Kᵀ [D][32], then V [32][D]) with the tile's 32 scales; lane p scores position p
//   as scale_p · Σ q · code (the scale factored out of the product), and each value's scale goes into its weight
//   (Σ_p (w_p · scale_p) · code_p); each code widened in a register as the product takes it. Shared memory: Q [4R][D]
//   floats, the tile's 32 · D bytes and 32 scales.
// - kv_write_s8: a warp a row of keys or values: the row's largest magnitude by the warp, its scale that over 127 (lane
//   0 writes it), each code the nearest of value / scale, a tie to even, within ±127 (a row of zeros: scale and codes 0):
//   KeyValueLayouts.RoundRows' rounding, bit for bit (IEEE division and conversion as the host's).
internal static partial class PtxKernels
{
    /// <summary>How a cache's stored rows are read (from the row type's description), or <see cref="None"/> where no kernel here reads them.</summary>
    internal enum StoredRead
    {
        /// <summary>No kernel reads such rows.</summary>
        None,

        /// <summary>Rows of float16 values, two to a word.</summary>
        Half16,

        /// <summary>Rows of bfloat16 values, two to a word.</summary>
        Brain16,

        /// <summary>Rows of signed 8-bit codes after their float32 scale.</summary>
        Codes8,
    }

    /// <summary>How rows of <paramref name="d"/> are read: a 16-bit IEEE float of 5 or 8 exponent bits a value, or signed 8-bit codes after one float32 scale over the row.</summary>
    internal static StoredRead StoredReadOf(Idrak.Abstraction.TypeDescription d)
    {
        ArgumentNullException.ThrowIfNull(d);
        return WordsReadOf(d) is var words and not StoredRead.None ? words
            : StoredReadOf(d, out var scales) == StoredRead.Codes8 && scales == CodeScales.Row ? StoredRead.Codes8 : StoredRead.None;
    }

    // Rows of 16-bit IEEE floats of 5 or 8 exponent bits a value (Half16, Brain16), else None.
    private static StoredRead WordsReadOf(Idrak.Abstraction.TypeDescription d)
    {
        if (d is { Values: 1, Bytes: 2, Scales: null or [], Mins: null or [], Sums: null or [], Group: 1, CodeOffset: 0,
                Code: { Kind: Idrak.Abstraction.NumberKind.Float, Bits: 16, Signed: true, Subnormals: true, Specials: Idrak.Abstraction.FloatSpecials.Ieee } code,
                Planes: [{ Offset: 0, Bits: 16, Group: 1, Stride: 0, Stream: false, Places: null, Radix: 0 }] })
        {
            return code is { Exponent: 5, Mantissa: 10, ExponentBias: 15 } ? StoredRead.Half16
                : code is { Exponent: 8, Mantissa: 7, ExponentBias: 127 } ? StoredRead.Brain16 : StoredRead.None;
        }

        return StoredRead.None;
    }

    /// <summary>
    /// How a cache's int8 rows hold their scales (from the row type's description, <see cref="StoredReadOf(Idrak.Abstraction.TypeDescription, out CodeScales)"/>):
    /// the values a scale covers (<see cref="Group"/>: a power of two from 4 to 32, or 0 where one scale covers the row:
    /// int8row's) and whether the scales are float16 (else float32). The scales come first, a row's codes from the first
    /// four-byte word after them.
    /// </summary>
    internal readonly record struct CodeScales(int Group, bool Half)
    {
        /// <summary>One float32 scale over the row (int8row's: RowScale).</summary>
        public static CodeScales Row => default;

        /// <summary>The largest group the kernels take.</summary>
        public const int MostGroup = 32;

        /// <summary>The scales a row of <paramref name="dim"/> values holds.</summary>
        public int Groups(int dim) => Group == 0 ? 1 : dim / Group;

        /// <summary>A scale's bytes.</summary>
        public int ScaleBytes => Half ? 2 : 4;

        /// <summary>The codes' first byte in a row of <paramref name="dim"/> values (the first word after the scales).</summary>
        public int CodesAt(int dim) => (Groups(dim) * ScaleBytes + 3) / 4 * 4;

        /// <summary>A row's bytes for <paramref name="dim"/> values.</summary>
        public int RowBytes(int dim) => CodesAt(dim) + dim;

        /// <summary>The kernels' name part: empty for the row's one float32 scale, else _g{Group} and h for float16 scales.</summary>
        public string Tag => this == Row ? "" : string.Create(CultureInfo.InvariantCulture, $"_g{Group}{(Half ? "h" : "")}");

        /// <summary>Its place among the <see cref="Places"/> a backend keeps kernels for: 0 the row's float32 scale, then by group and scale type.</summary>
        public int Place => Group == 0 ? (Half ? 1 : 0) : 2 * BitOperations.Log2((uint)Group) - 2 + (Half ? 1 : 0);

        /// <summary>The places of <see cref="Place"/>: the row's scale of either type, and groups 4 to 32 of either.</summary>
        public const int Places = 10;
    }

    /// <summary>
    /// How rows of <paramref name="d"/> are read, as <see cref="StoredReadOf(Idrak.Abstraction.TypeDescription)"/>, with int8
    /// rows of any of <see cref="CodeScales"/>' forms: signed 8-bit codes after their scales (float32 or float16), one over
    /// the row or one a group of a power of two from 4 to 32 values, the codes from the first word after them.
    /// </summary>
    internal static StoredRead StoredReadOf(Idrak.Abstraction.TypeDescription d, out CodeScales scales)
    {
        ArgumentNullException.ThrowIfNull(d);
        scales = CodeScales.Row;
        if (d is not { Scales: [{ Type: { Kind: Idrak.Abstraction.NumberKind.Float, Signed: true, Subnormals: true, Specials: Idrak.Abstraction.FloatSpecials.Ieee } type, Offset: 0, Pieces: null, Bias: 0 } scale],
                Mins: null or [], Sums: null or [], Group: 1, CodeOffset: 0, Code: { Kind: Idrak.Abstraction.NumberKind.Integer, Signed: true, Bits: 8 },
                Planes: [{ Bits: 8, Group: 1, Stride: 0, Stream: false, Places: null, Radix: 0 } plane] })
        {
            return WordsReadOf(d);
        }

        bool half = type is { Bits: 16, Exponent: 5, Mantissa: 10, ExponentBias: 15 };
        if (!half && type is not { Bits: 32, Exponent: 8, Mantissa: 23, ExponentBias: 127 })
        {
            return StoredRead.None;
        }

        int group = scale.Values == d.Values ? 0 : scale.Values;
        if (group != 0 && (group < 4 || group > CodeScales.MostGroup || !BitOperations.IsPow2(group) || d.Values % group != 0))
        {
            return StoredRead.None;
        }

        var made = new CodeScales(group, half);
        if (plane.Offset != made.CodesAt(d.Values) || d.Bytes != made.RowBytes(d.Values))
        {
            return StoredRead.None;
        }

        scales = made;
        return StoredRead.Codes8;
    }

    /// <summary>
    /// The class of head size <paramref name="dim"/> for the stored-row kernels read as <paramref name="read"/> (the
    /// smallest of 128, 256, 512, 1024 that holds it), or 0 where they do not take it (16-bit rows of an odd head size;
    /// 8-bit codes of one not a multiple of 4: a row's codes are read a word at a time; past the largest class).
    /// </summary>
    internal static int SpanStoredDim(int dim, StoredRead read) => read switch
    {
        StoredRead.Half16 or StoredRead.Brain16 => SpanHalfGenericDim(dim),
        StoredRead.Codes8 => dim % 4 == 0 ? SpanHalfGenericDim(dim) : 0,
        _ => 0,
    };

    /// <summary>Dynamic shared memory of the stored-row kernel of class <paramref name="d"/> (bytes).</summary>
    internal static int SpanStoredShared(int d, StoredRead read, CodeScales scales = default) =>
        read == StoredRead.Codes8 ? 4 * SpanHalfGenericRows(d) * d + 32 * d + 4 * 32 * scales.Groups(d) : SpanHalfGenericShared(d);

    /// <summary>The stored-row attention kernel's name for class <paramref name="d"/>.</summary>
    internal static string SpanStoredName(StoredRead read, int d, CodeScales scales = default) =>
        string.Create(CultureInfo.InvariantCulture, $"attention_spans_{Tag(read)}{scales.Tag}_d{d}");

    /// <summary>The stored-row write's name.</summary>
    internal static string StoredWriteName(StoredRead read, CodeScales scales = default) => string.Create(CultureInfo.InvariantCulture, $"kv_write_{Tag(read)}{scales.Tag}");

    /// <summary>Parameters each stored-row write declares (as <see cref="HalfWriteAnyParameterCount"/>: the 16-bit ones its pairs, the codes' write its head size).</summary>
    internal const int StoredWriteParameterCount = 10;

    private static string Tag(StoredRead read) => read switch
    {
        StoredRead.Half16 => "sh",
        StoredRead.Brain16 => "sb",
        StoredRead.Codes8 => "s8",
        _ => throw new ArgumentOutOfRangeException(nameof(read), read, "No kernel reads such rows."),
    };

    /// <summary>
    /// The stored-row module of class <paramref name="d"/> read as <paramref name="read"/> (PTX 6.0, sm_50): its attention
    /// kernel (<see cref="SpanHalfParameterCount"/> parameters) and its write (<see cref="StoredWriteParameterCount"/>).
    /// </summary>
    internal static (string Name, string Source) SpanStoredModule(PtxHeader header, int d, StoredRead read, CodeScales scales = default)
    {
        string attention = SpanStoredName(read, d, scales), write = StoredWriteName(read, scales);
        var (name, _, source) = Module(header, string.Create(CultureInfo.InvariantCulture, $"attention spans stored {Tag(read)}{scales.Tag} d{d}"), [attention, write], sb =>
        {
            if (read == StoredRead.Codes8)
            {
                SpanCodesGeneric(sb, d, attention, scales);
                CodesWrite(sb, write, scales);
            }
            else
            {
                SpanHalfGeneric(sb, d, attention, brain: read == StoredRead.Brain16);
                HalfWriteAny(sb, write, brain: read == StoredRead.Brain16);
            }
        }, version: "6.0", target: "sm_50");
        return (name, source);
    }

    private static void SpanCodesGeneric(StringBuilder sb, int d, string name, CodeScales scales)
    {
        int r = 1024 / d, j = d / 32, block = 4 * r;
        bool grouped = scales != CodeScales.Row;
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
                .reg .f32 %softcap, %captmp, %ks;
                .reg .pred %capped;
                .reg .f32 %o<{{r * j}}>;
                .reg .f32 %m<{{r}}>;
                .reg .f32 %l<{{r}}>;
                .reg .f32 %s<{{r}}>;
                .reg .f32 %f<24>;
                .reg .b32 %r<64>;
                .reg .b64 %rd<24>;
                .reg .pred %dv<{{j}}>;
                .reg .b32 %cv<{{j}}>;
                .reg .f32 %pv<{{j}}>;
                .reg .f32 %t<{{r}}>;
                .reg .b32 %vo<{{j}}>;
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
            {{CodesLayout(scales)}}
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
                add.u32 %r35, %r4, %r56;
                mul.wide.u32 %rd8, %r12, %r35;
                add.u64 %rd13, %rd2, %rd8;
                add.u64 %rd14, %rd3, %rd8;
                mov.u32 %r30, {{name}}_smem;
                add.u32 %r31, %r30, {{4 * block * d}};
                add.u32 %r36, %r31, {{32 * d}};
                shr.u32 %r32, %r4, 2;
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

        // The block's keys: the smallest start and largest end of the lanes' rows (as the float16 kernel's).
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
            if (grouped)
            {
                // The scales' space offset of dimension slot c's group (lane + 32c's): its row of 32 positions' scales.
                s.AppendLine("    div.u32 %r38, %r38, %r58;");
                s.AppendLine(CultureInfo.InvariantCulture, $"    shl.b32 %vo{c}, %r38, 7;");
            }
        }

        // A tile: the 32 keys' scales (threads 0 to 31; 0 past the block's keys), then Kᵀ as the stored bytes (thread t the
        // word w = t / 32 of key c = t % 32: its four codes to Kᵀ[4w .. 4w + 3][c]), then the scores, lane p position p,
        // its scale applied once after the dot.
        s.AppendLine(CultureInfo.InvariantCulture, $$"""
                mov.u32 %r39, %from;
            TILE:
                setp.ge.u32 %p4, %r39, %to;
                @%p4 bra TILE_END;
                bar.sync 0;
            {{CodesScales("%rd13", scales, "KS")}}
                mov.u32 %r14, %r6;
            KL:
                setp.ge.u32 %p1, %r14, %r33;
                @%p1 bra KL_END;
                and.b32 %r15, %r14, 31;
                shr.u32 %r16, %r14, 5;
                add.u32 %r17, %r39, %r15;
                setp.lt.u32 %p2, %r17, %to;
                mul.wide.u32 %rd15, %r17, %r35;
                add.u64 %rd15, %rd15, %rd13;
                mul.wide.u32 %rd16, %r16, 4;
                add.u64 %rd15, %rd15, %rd16;
                mov.b32 %w0, 0;
                add.u64 %rd15, %rd15, %rd21;
                @%p2 ld.global.b32 %w0, [%rd15];
                shl.b32 %r19, %r16, 7;
                add.u32 %r19, %r19, %r15;
                add.u32 %r19, %r19, %r31;
                st.shared.u8 [%r19], %w0;
                shr.u32 %w1, %w0, 8;
                st.shared.u8 [%r19+32], %w1;
                shr.u32 %w1, %w0, 16;
                st.shared.u8 [%r19+64], %w1;
                shr.u32 %w1, %w0, 24;
                st.shared.u8 [%r19+96], %w1;
                add.u32 %r14, %r14, 128;
                bra KL;
            KL_END:
                bar.sync 0;
                shl.b32 %r19, %r7, 2;
                add.u32 %r19, %r19, %r36;
                ld.shared.f32 %ks, [%r19];
            """);
        for (int i = 0; i < r; i++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"    mov.f32 %s{i}, 0f00000000;");
        }

        s.AppendLine(CultureInfo.InvariantCulture, $$"""
                add.u32 %r40, %r7, %r31;
                mul.lo.u32 %r42, %r8, {{4 * r * d}};
                add.u32 %r42, %r42, %r30;
                mov.u32 %r44, 0;
            """);
        if (grouped)
        {
            // A group's dot at a time (%r58 dimensions), its key scale applied once to it: scale[g][p] at the scales'
            // space + (g · 32 + p) · 4.
            s.AppendLine("    shl.b32 %r53, %r7, 2;");
            s.AppendLine("    add.u32 %r53, %r53, %r36;");
            s.AppendLine("GDOT:");
            s.AppendLine("    setp.ge.u32 %p5, %r44, %r4;");
            s.AppendLine("    @%p5 bra DOT_END;");
            for (int i = 0; i < r; i++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"    mov.f32 %t{i}, 0f00000000;");
            }

            s.AppendLine("    add.u32 %r54, %r44, %r58;");
        }

        s.AppendLine(CultureInfo.InvariantCulture, $$"""
            DOT:
                setp.ge.u32 %p5, %r44, {{(grouped ? "%r54" : "%r4")}};
                @%p5 bra {{(grouped ? "DOT_GROUP" : "DOT_END")}};
                ld.shared.s8 %r48, [%r40];
                cvt.rn.f32.s32 %f4, %r48;
            """);
        for (int i = 0; i < r; i++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"    ld.shared.f32 %f5, [%r42+{i * d * 4}];");
            s.AppendLine(CultureInfo.InvariantCulture, $"    fma.rn.f32 %{(grouped ? "t" : "s")}{i}, %f5, %f4, %{(grouped ? "t" : "s")}{i};");
        }

        // The keys' scales, then V as the stored bytes over Kᵀ's space with the values' scales over the keys' (thread t the
        // word w = t % (dim / 4) of key c = t / (dim / 4): coalesced reads, consecutive writes; zeros past the block's keys).
        s.AppendLine("""
                add.u32 %r40, %r40, 32;
                add.u32 %r42, %r42, 4;
                add.u32 %r44, %r44, 1;
                bra DOT;
            """);
        if (grouped)
        {
            s.AppendLine("DOT_GROUP:");
            s.AppendLine("    ld.shared.f32 %ks, [%r53];");
            s.AppendLine("    add.u32 %r53, %r53, 128;");
            for (int i = 0; i < r; i++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"    fma.rn.f32 %s{i}, %t{i}, %ks, %s{i};");
            }

            s.AppendLine("    bra GDOT;");
        }

        s.AppendLine("DOT_END:");
        for (int i = 0; !grouped && i < r; i++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"    mul.f32 %s{i}, %s{i}, %ks;");
        }

        s.AppendLine(CultureInfo.InvariantCulture, $$"""
                bar.sync 0;
            {{CodesScales("%rd14", scales, "VS")}}
                mov.u32 %r14, %r6;
            VL:
                setp.ge.u32 %p1, %r14, %r33;
                @%p1 bra VL_END;
                div.u32 %r15, %r14, %r32;
                rem.u32 %r16, %r14, %r32;
                add.u32 %r17, %r39, %r15;
                setp.lt.u32 %p2, %r17, %to;
                mul.wide.u32 %rd15, %r17, %r35;
                add.u64 %rd15, %rd15, %rd14;
                mul.wide.u32 %rd16, %r16, 4;
                add.u64 %rd15, %rd15, %rd16;
                mov.b32 %w0, 0;
                add.u64 %rd15, %rd15, %rd21;
                @%p2 ld.global.b32 %w0, [%rd15];
                mul.lo.u32 %r20, %r15, {{d}};
                shl.b32 %r19, %r16, 2;
                add.u32 %r20, %r20, %r19;
                add.u32 %r20, %r20, %r31;
                st.shared.b32 [%r20], %w0;
                add.u32 %r14, %r14, 128;
                bra VL;
            VL_END:
                bar.sync 0;
                add.u32 %r45, %r39, %r7;
                add.u32 %r46, %r7, %r31;
            """);
        for (int i = 0; i < r; i++)
        {
            // Scale, cap, bias and mask by the row's range, then the online softmax update for row i and its weighted
            // values (each weight times its value's scale, each code widened in a register as the product takes it).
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
            s.AppendLine("    mov.u32 %r51, %r36;");
            s.AppendLine("    mov.u32 %r20, 0;");
            s.AppendLine(CultureInfo.InvariantCulture, $"SPV{i}:");
            s.AppendLine("    setp.ge.u32 %p8, %r20, 32;");
            s.AppendLine(CultureInfo.InvariantCulture, $"    @%p8 bra SPV{i}_END;");
            s.AppendLine("    shfl.sync.idx.b32 %f13, %f11, %r20, 31, 0xffffffff;");
            if (!grouped)
            {
                s.AppendLine("    ld.shared.f32 %f17, [%r51];");
                s.AppendLine("    mul.f32 %f13, %f13, %f17;");
            }

            // A register per dimension slot, all loaded before any is used (as the float16 kernel's PV loop).
            for (int c = 0; c < j; c++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"    @%dv{c} ld.shared.s8 %cv{c}, [%r47+{32 * c}];");
            }

            for (int c = 0; c < j; c++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"    @%dv{c} cvt.rn.f32.s32 %pv{c}, %cv{c};");
                if (grouped)
                {
                    // The weight times slot c's group's value scale of the position.
                    s.AppendLine(CultureInfo.InvariantCulture, $"    add.u32 %r55, %r51, %vo{c};");
                    s.AppendLine(CultureInfo.InvariantCulture, $"    @%dv{c} ld.shared.f32 %f17, [%r55];");
                    s.AppendLine(CultureInfo.InvariantCulture, $"    @%dv{c} mul.f32 %f18, %f13, %f17;");
                    s.AppendLine(CultureInfo.InvariantCulture, $"    @%dv{c} fma.rn.f32 %o{i * j + c}, %f18, %pv{c}, %o{i * j + c};");
                }
                else
                {
                    s.AppendLine(CultureInfo.InvariantCulture, $"    @%dv{c} fma.rn.f32 %o{i * j + c}, %f13, %pv{c}, %o{i * j + c};");
                }
            }

            s.AppendLine(CultureInfo.InvariantCulture, $"    add.u32 %r47, %r47, {d};");
            s.AppendLine("    add.u32 %r51, %r51, 4;");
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

    // The rows' layout in registers (CodeScales): %r57 the scales a row holds, %r58 the values a scale covers, %r56 the
    // codes' first byte in a row (also %rd21): the first word after the scales. Expects the head size in %r4.
    private static string CodesLayout(CodeScales scales) => (scales.Group == 0
        ? "    mov.u32 %r57, 1;\n    mov.u32 %r58, %r4;\n"
        : string.Create(CultureInfo.InvariantCulture, $"    shr.u32 %r57, %r4, {BitOperations.Log2((uint)scales.Group)};\n    mov.u32 %r58, {scales.Group};\n"))
        + string.Create(CultureInfo.InvariantCulture, $"""
                shl.b32 %r56, %r57, {(scales.Half ? 1 : 2)};
                add.u32 %r56, %r56, 3;
                and.b32 %r56, %r56, 0xFFFFFFFC;
                cvt.u64.u32 %rd21, %r56;
            """);

    // The tile's 32 rows' scales (keys or values: their head's rows at `rows`) into the scales' space, scale g of key c at
    // (g · 32 + c) · 4 (one a row: thread t < 32 key %r39 + t's), 0 past the block's keys: threads t of the block over the
    // tile's 32 · %r57 scales, key t / %r57's scale t % %r57 (float16 scales widened). Uses %p1, %p2, %r14 to %r17, %r19,
    // %r52, %rd15, %rd16, %f2, %hh0; `label` its loop's.
    private static string CodesScales(string rows, CodeScales scales, string label) => scales != CodeScales.Row ? string.Create(CultureInfo.InvariantCulture, $"""
            mov.u32 %r14, %r6;
            shl.b32 %r52, %r57, 5;
        {label}:
            setp.ge.u32 %p1, %r14, %r52;
            @%p1 bra {label}_END;
            div.u32 %r15, %r14, %r57;
            rem.u32 %r16, %r14, %r57;
            add.u32 %r17, %r39, %r15;
            setp.lt.u32 %p2, %r17, %to;
            mul.wide.u32 %rd15, %r17, %r35;
            add.u64 %rd15, %rd15, {rows};
            mul.wide.u32 %rd16, %r16, {scales.ScaleBytes};
            add.u64 %rd15, %rd15, %rd16;
            mov.f32 %f2, 0f00000000;
        {(scales.Half ? "    mov.b16 %hh0, 0;\n    @%p2 ld.global.b16 %hh0, [%rd15];\n    cvt.f32.f16 %f2, %hh0;" : "    @%p2 ld.global.f32 %f2, [%rd15];")}
            shl.b32 %r19, %r16, 5;
            add.u32 %r19, %r19, %r15;
            shl.b32 %r19, %r19, 2;
            add.u32 %r19, %r19, %r36;
            st.shared.f32 [%r19], %f2;
            add.u32 %r14, %r14, 128;
            bra {label};
        {label}_END:
        """) : $"""
            setp.lt.u32 %p1, %r6, 32;
            add.u32 %r17, %r39, %r6;
            setp.lt.u32 %p2, %r17, %to;
            and.pred %p2, %p2, %p1;
            mul.wide.u32 %rd15, %r17, %r35;
            add.u64 %rd15, %rd15, {rows};
            mov.f32 %f2, 0f00000000;
            @%p2 ld.global.f32 %f2, [%rd15];
            shl.b32 %r19, %r6, 2;
            add.u32 %r19, %r19, %r36;
            @%p1 st.shared.f32 [%r19], %f2;
        """;

    // kv_write_s8: keys and values [heads, steps, dim] (float32) rounded into the caches of int8 rows (`scales`: their scales
    // first, float32 or float16, then the codes from the first word after them) at slots pos + s (past the capacity: not
    // written): a warp a row, the keys' rows first, then the values' (n = 2 · heads · steps rows); dim a multiple of 4.
    // One scale over the row: the row's largest magnitude by the warp, its scale that over 127 (lane 0 writes it), then each
    // code. A scale a group of G (a power of two up to 32): the row a warp's 32 values at a time, each group's largest
    // magnitude by its G lanes' butterflies, its scale written by its first lane, each lane's code by its group's scale.
    // Each scale rounded to its type (the nearest float16, a tie to even), each code the nearest of value / scale as stored,
    // a tie to even, within ±127 (a group of zeros: scale and codes 0): KeyValueLayouts.RoundRows' rounding, bit for bit
    // (IEEE division and conversion as the host's).
    private static void CodesWrite(StringBuilder sb, string name, CodeScales scales)
    {
        sb.AppendLine($$"""
        .visible .entry {{name}}(
            .param .u64 p_keys, .param .u64 p_values, .param .u64 p_ckeys, .param .u64 p_cvalues, .param .u64 p_pos,
            .param .u32 p_heads, .param .u32 p_steps, .param .u32 p_cap, .param .u32 p_dim, .param .u32 p_n
        )
        {{EntryOpen()}}
            .reg .pred %p<8>;
            .reg .b32 %r<32>;
            .reg .b64 %rd<12>;
            .reg .f32 %f<8>;
            .reg .b16 %hs;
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
            ld.param.u32 %r3, [p_dim];
            ld.param.u32 %r4, [p_n];
            mov.u32 %r5, %ctaid.x;
            mov.u32 %r6, %ntid.x;
            mov.u32 %r7, %tid.x;
            mad.lo.u32 %r5, %r5, %r6, %r7;
            and.b32 %r8, %r7, 31;
            shr.u32 %r9, %r5, 5;
            setp.ge.u32 %p0, %r9, %r4;
            @%p0 bra DONE;
            shr.u32 %r10, %r4, 1;
            setp.ge.u32 %p1, %r9, %r10;
            @%p1 sub.u32 %r9, %r9, %r10;
            selp.b64 %rd6, %rd2, %rd1, %p1;
            selp.b64 %rd7, %rd4, %rd3, %p1;
            rem.u32 %r11, %r9, %r1;
            div.u32 %r12, %r9, %r1;
            ld.global.f32 %f0, [%rd5];
            cvt.rzi.u32.f32 %r13, %f0;
            add.u32 %r13, %r13, %r11;
            setp.ge.u32 %p2, %r13, %r2;
            @%p2 bra DONE;
            mul.wide.u32 %rd8, %r9, %r3;
            shl.b64 %rd8, %rd8, 2;
            add.u64 %rd8, %rd8, %rd6;
            mad.lo.u32 %r14, %r12, %r2, %r13;
        {{CodesRowBytes(scales)}}
            mul.wide.u32 %rd9, %r14, %r15;
            add.u64 %rd9, %rd9, %rd7;
        """);
        if (scales.Group == 0)
        {
            sb.AppendLine($$"""
            mov.f32 %f1, 0f00000000;
            mov.u32 %r16, %r8;
        AMAX:
            setp.ge.u32 %p3, %r16, %r3;
            @%p3 bra AMAX_END;
            mul.wide.u32 %rd10, %r16, 4;
            add.u64 %rd10, %rd10, %rd8;
            ld.global.f32 %f2, [%rd10];
            abs.f32 %f2, %f2;
            max.f32 %f1, %f1, %f2;
            add.u32 %r16, %r16, 32;
            bra AMAX;
        AMAX_END:
            shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff;
            max.f32 %f1, %f1, %f2;
            shfl.sync.bfly.b32 %f2, %f1, 8, 31, 0xffffffff;
            max.f32 %f1, %f1, %f2;
            shfl.sync.bfly.b32 %f2, %f1, 4, 31, 0xffffffff;
            max.f32 %f1, %f1, %f2;
            shfl.sync.bfly.b32 %f2, %f1, 2, 31, 0xffffffff;
            max.f32 %f1, %f1, %f2;
            shfl.sync.bfly.b32 %f2, %f1, 1, 31, 0xffffffff;
            max.f32 %f1, %f1, %f2;
            div.rn.f32 %f3, %f1, 0f42FE0000;
            {{(scales.Half ? "cvt.rn.f16.f32 %hs, %f3;\n    cvt.f32.f16 %f3, %hs;" : "")}}
            setp.eq.u32 %p4, %r8, 0;
            @%p4 {{(scales.Half ? "st.global.b16 [%rd9], %hs;" : "st.global.f32 [%rd9], %f3;")}}
            setp.eq.f32 %p5, %f3, 0f00000000;
            mov.u32 %r16, %r8;
        CODES:
            setp.ge.u32 %p3, %r16, %r3;
            @%p3 bra DONE;
            mul.wide.u32 %rd10, %r16, 4;
            add.u64 %rd10, %rd10, %rd8;
            ld.global.f32 %f2, [%rd10];
            div.rn.f32 %f4, %f2, %f3;
            cvt.rni.s32.f32 %r17, %f4;
            min.s32 %r17, %r17, 127;
            max.s32 %r17, %r17, -127;
            @%p5 mov.u32 %r17, 0;
            cvt.u64.u32 %rd11, %r16;
            add.u64 %rd11, %rd11, %rd9;
            st.global.u8 [%rd11+4], %r17;
            add.u32 %r16, %r16, 32;
            bra CODES;
        DONE:
            ret;
        }
        """);
            return;
        }

        int g = scales.Group, lg = BitOperations.Log2((uint)g);
        var t = new StringBuilder();
        t.AppendLine(CultureInfo.InvariantCulture, $$"""
                mov.u32 %r16, 0;
            GW:
                setp.ge.u32 %p3, %r16, %r3;
                @%p3 bra DONE;
                add.u32 %r19, %r16, %r8;
                setp.lt.u32 %p6, %r19, %r3;
                mul.wide.u32 %rd10, %r19, 4;
                add.u64 %rd10, %rd10, %rd8;
                mov.f32 %f2, 0f00000000;
                @%p6 ld.global.f32 %f2, [%rd10];
                abs.f32 %f1, %f2;
            """);
        for (int offset = g / 2; offset >= 1; offset /= 2)
        {
            t.AppendLine(CultureInfo.InvariantCulture, $"    shfl.sync.bfly.b32 %f5, %f1, {offset}, 31, 0xffffffff;");
            t.AppendLine("    max.f32 %f1, %f1, %f5;");
        }

        t.AppendLine(CultureInfo.InvariantCulture, $$"""
                div.rn.f32 %f3, %f1, 0f42FE0000;
                {{(scales.Half ? "cvt.rn.f16.f32 %hs, %f3;\n    cvt.f32.f16 %f3, %hs;" : "")}}
                and.b32 %r20, %r19, {{g - 1}};
                setp.eq.u32 %p4, %r20, 0;
                and.pred %p4, %p4, %p6;
                shr.u32 %r20, %r19, {{lg}};
                mul.wide.u32 %rd11, %r20, {{scales.ScaleBytes}};
                add.u64 %rd11, %rd11, %rd9;
                @%p4 {{(scales.Half ? "st.global.b16 [%rd11], %hs;" : "st.global.f32 [%rd11], %f3;")}}
                setp.eq.f32 %p5, %f3, 0f00000000;
                div.rn.f32 %f4, %f2, %f3;
                cvt.rni.s32.f32 %r17, %f4;
                min.s32 %r17, %r17, 127;
                max.s32 %r17, %r17, -127;
                @%p5 mov.u32 %r17, 0;
                add.u32 %r21, %r19, %r18;
                cvt.u64.u32 %rd11, %r21;
                add.u64 %rd11, %rd11, %rd9;
                @%p6 st.global.u8 [%rd11], %r17;
                add.u32 %r16, %r16, 32;
                bra GW;
            DONE:
                ret;
            }
            """);
        sb.Append(t);
    }

    // The row's bytes of a cache of int8 rows (CodeScales) in %r15, its codes' first byte in %r18 (the first word after the
    // scales). Expects the head size in %r3.
    private static string CodesRowBytes(CodeScales scales) => string.Create(CultureInfo.InvariantCulture, $"""
            {(scales.Group == 0 ? "mov.u32 %r18, 1;" : $"shr.u32 %r18, %r3, {BitOperations.Log2((uint)scales.Group)};")}
            shl.b32 %r18, %r18, {(scales.Half ? 1 : 2)};
            add.u32 %r18, %r18, 3;
            and.b32 %r18, %r18, 0xFFFFFFFC;
            add.u32 %r15, %r3, %r18;
        """);
}
