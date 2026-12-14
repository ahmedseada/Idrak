// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;

namespace Idrak.Gpu.Cuda;

// The described lane's float tile (prompts of a plain float weight: one value a code of 16 or 32 bits, float16, bfloat16 or
// float32 as stored, no factors): y [m, n] = x [m, k] · Wᵀ, W n rows of k values as stored, x float32 as it is (exact). The
// register-tiled float32 product's structure (GemmTiled): a block of 256 threads a tile of Rows rows of x by Columns rows
// of W, each thread TM × TN outputs; k in steps of 8, the next step's x and W loaded into registers while this step's are
// multiplied from shared memory. W's step: thread c < Columns reads its row's 8 values as stored (16 bytes of 16-bit codes,
// 32 of float32) and stores them as stored, transposed ([k][column]: 16-bit codes as 16 bits); each thread widens the
// values it multiplies in registers as it reads them from shared memory (float16 by cvt.f32.f16, bfloat16 by its bits
// shifted into float32's high half: exact), so no wider copy of a weight is made anywhere. Any k and any n: a step's loads
// are as wide as the rows' alignment lets them be (the module's: W's rows `align` bytes, x's float32 rows the same k's,
// 16 bytes at most; narrower loads, down to a value each, where k is not a multiple of 8), each load predicated on its own
// first value inside the split (k a multiple of its values, so a load lies wholly inside or wholly past it), the values
// past k, past the split, past m's rows and past n's rows zeros that are never stored: k's tail is the last step's, done
// by the same lane, and the zeros it adds leave every sum as it was. Each output adds its k terms in
// k's order (fma.rn: x's value times W's) into a fresh partial a block of Block values of k, the partial added to the
// output's float32 sum at the block's end; one sum a split: k split over the grid's z (p_per values a split, a multiple of
// 8), each split's sums into its own [m, n] (p_mn floats apart), added in split order afterwards (SplitSum).
internal static partial class PtxKernels
{
    /// <summary>
    /// The float tile's shapes (rows of x, rows of W a block of 256 threads) and the values of k a block of each output's
    /// terms is summed over before it is added to the output's sum (8, 32 or 64: SIMT split sums), each a measured candidate
    /// with its k splits.
    /// </summary>
    internal static readonly (int Rows, int Columns, int Block)[] DescribedTiles = [.. new[] { 8, 32, 64 }.SelectMany(block =>
        new[] { (128, 128), (128, 64), (64, 128), (64, 64) }.Select(t => (t.Item1, t.Item2, block)))];

    /// <summary>
    /// Whether the float tile reads plan <paramref name="p"/>: one value a code, a single plane of a whole 16- or 32-bit float
    /// (float16, bfloat16 or float32 as stored), no factors and no offset, values in their own bytes.
    /// </summary>
    internal static bool DescribedTileReads(DescribedPlan p) =>
        p.RowsReason is null && p.Factors.Length == 0 && !p.Wide && p.Description is { Values: 1, Group: 1, CodeOffset: 0, Planes: [{ Offset: 0, Group: 1, Places: null, Radix: 0, Stream: false } plane] } d
        && d.Code.Width == 1 && plane.Bits == d.Code.Bits && d.Bytes * 8 == plane.Bits
        && (p.CodeRead == DescribedPlan.Read.Half && plane.Bits == 16 || p.CodeRead == DescribedPlan.Read.High && plane.Bits == 16 || p.CodeRead == DescribedPlan.Read.Float32);

    /// <summary>The float tile's kernel in tile shape <paramref name="shape"/> (DescribedTiles) for rows of <paramref name="align"/> bytes' alignment.</summary>
    internal static string DescribedTileName(DescribedPlan p, int align, int shape) =>
        DescribedModuleName(p, align, true) + string.Create(CultureInfo.InvariantCulture, $"_tile{DescribedTiles[shape].Rows}x{DescribedTiles[shape].Columns}b{DescribedTiles[shape].Block}");

    private static void DescribedTile(StringBuilder sb, DescribedPlan p, int align, int shape)
    {
        const int K = 8, Threads = 256;
        var (rows, columns, block) = DescribedTiles[shape];
        int tm = rows / 16, tn = columns / 16, halvesM = tm / 4, halvesN = tn / 4, strideM = rows / halvesM, strideN = columns / halvesN;
        int codeBytes = p.Description.Bytes, stepBytes = K * codeBytes;
        // A load's width from the rows' alignment: W's `align` bytes (a row of k codes; at most 16), x's float32 rows those of
        // the same k (4 / codeBytes times W's, at most 16): its values a load, a multiple of which k is.
        int wBytes = Math.Min(16, align), wValues = wBytes / codeBytes, xValues = Math.Min(16, align * (4 / codeBytes)) / 4;
        string name = DescribedTileName(p, align, shape);
        var s = new StringBuilder();
        s.AppendLine(CultureInfo.InvariantCulture, $$"""
            .visible .entry {{name}}(
                .param .u64 p_a, .param .u64 p_b, .param .u64 p_c,
                .param .u32 p_m, .param .u32 p_n, .param .u32 p_k, .param .u32 p_per, .param .u64 p_mn
            )
            .maxntid {{Threads}}, 1, 1
            {{EntryOpen()}}
                .reg .pred %p<26>;
                .reg .f32 %acc<{{tm * tn}}>;
                .reg .f32 %part<{{tm * tn}}>;
                .reg .f32 %fa<{{tm}}>;
                .reg .f32 %fb<{{tn}}>;
                .reg .f32 %la<4>;
                .reg .b32 %w<8>;
                .reg .b16 %h<2>;
                .reg .b16 %c<8>;
                .reg .b32 %r<56>;
                .reg .b64 %rd<32>;
                .shared .align 16 .f32 {{name}}_as[{{2 * K * rows}}];
                .shared .align 16 .{{(codeBytes == 4 ? "f32" : "b16")}} {{name}}_bs[{{2 * K * columns}}];
                ld.param.u64 %rd1, [p_a];
                ld.param.u64 %rd2, [p_b];
                ld.param.u64 %rd3, [p_c];
                cvta.to.global.u64 %rd1, %rd1;
                cvta.to.global.u64 %rd2, %rd2;
                cvta.to.global.u64 %rd3, %rd3;
                ld.param.u32 %r1, [p_m];
                ld.param.u32 %r2, [p_n];
                ld.param.u32 %r3, [p_k];
                ld.param.u32 %r4, [p_per];
                ld.param.u64 %rd4, [p_mn];
                // The split: k from %r11 to %r12; its sums at c + z · mn.
                mov.u32 %r40, %ctaid.z;
                mul.lo.u32 %r11, %r40, %r4;
                add.u32 %r12, %r11, %r4;
                min.u32 %r12, %r12, %r3;
                cvt.u64.u32 %rd5, %r40;
                mul.lo.u64 %rd5, %rd5, %rd4;
                shl.b64 %rd5, %rd5, 2;
                add.u64 %rd3, %rd3, %rd5;
                mov.u32 %r6, %tid.x;
                and.b32 %r7, %r6, 15;
                shr.u32 %r8, %r6, 4;
                mov.u32 %r9, %ctaid.y;
                mul.lo.u32 %r9, %r9, {{rows}};
                mov.u32 %r10, %ctaid.x;
                mul.lo.u32 %r10, %r10, {{columns}};
                mov.u32 %r13, {{name}}_as;
                mov.u32 %r14, {{name}}_bs;
                // x's load: row tid / 2 of the tile, values 4 (tid % 2) .. + 3 of the step (threads below rows · 2).
                setp.lt.u32 %p1, %r6, {{rows * 2}};
                shr.u32 %r15, %r6, 1;
                and.b32 %r16, %r6, 1;
                shl.b32 %r16, %r16, 2;
                add.u32 %r17, %r9, %r15;
                setp.lt.u32 %p2, %r17, %r1;
                mul.wide.u32 %rd10, %r17, %r3;
                shl.b64 %rd10, %rd10, 2;
                add.u64 %rd10, %rd10, %rd1;
                // its shared offset: [4 (tid % 2) + i][row]
                mul.lo.u32 %r18, %r16, {{rows * 4}};
                shl.b32 %r19, %r15, 2;
                add.u32 %r18, %r18, %r19;
                // W's load: weight row n0 + tid of the tile, the step's 8 values as stored (threads below columns).
                setp.lt.u32 %p3, %r6, {{columns}};
                add.u32 %r22, %r10, %r6;
                setp.lt.u32 %p4, %r22, %r2;
                and.pred %p3, %p3, %p4;
                mul.wide.u32 %rd11, %r22, %r3;
                mul.lo.u64 %rd11, %rd11, {{codeBytes}};
                add.u64 %rd11, %rd11, %rd2;
                // its shared offset: [k][column tid] (a code's bytes a column)
                mul.lo.u32 %r23, %r6, {{codeBytes}};
                // This thread's fragments: x's rows ty·4 (+ rows / 2), W's columns tx·4 (+ columns / 2).
                shl.b32 %r25, %r8, 4;
                add.u32 %r25, %r25, %r13;
                mul.lo.u32 %r26, %r7, {{4 * codeBytes}};
                add.u32 %r26, %r26, %r14;
            """);
        for (int i = 0; i < tm * tn; i++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"    mov.f32 %acc{i}, 0f00000000;");
        }

        // Four W values of a step from shared memory into %fb{first} .. + 3, float32: a float32 code as stored; 16-bit codes
        // read as stored (two words) and widened in registers.
        string Fragment(int kk, int h)
        {
            int at = (kk * columns + h * strideN) * codeBytes;
            if (codeBytes == 4)
            {
                return string.Create(CultureInfo.InvariantCulture, $"    ld.shared.v4.f32 {{%fb{4 * h}, %fb{4 * h + 1}, %fb{4 * h + 2}, %fb{4 * h + 3}}}, [%r37+{at}];\n");
            }

            var w = new StringBuilder();
            w.AppendLine(CultureInfo.InvariantCulture, $"    ld.shared.v2.b32 {{%r44, %r45}}, [%r37+{at}];");
            for (int v = 0; v < 4; v++)
            {
                string word = v < 2 ? "%r44" : "%r45";
                if (p.CodeRead == DescribedPlan.Read.Half)
                {
                    if (v % 2 == 0)
                    {
                        w.AppendLine(CultureInfo.InvariantCulture, $"    mov.b32 {{%h0, %h1}}, {word};");
                    }

                    w.AppendLine(CultureInfo.InvariantCulture, $"    cvt.f32.f16 %fb{4 * h + v}, %h{v % 2};");
                }
                else
                {
                    // bfloat16: its bits are float32's high half (exact).
                    w.AppendLine(v % 2 == 0 ? string.Create(CultureInfo.InvariantCulture, $"    shl.b32 %r46, {word}, 16;") : string.Create(CultureInfo.InvariantCulture, $"    and.b32 %r46, {word}, -65536;"));
                    w.AppendLine(CultureInfo.InvariantCulture, $"    mov.b32 %fb{4 * h + v}, %r46;");
                }
            }

            return w.ToString();
        }
        // A step's loads at k %r30 (into %la, %w; zeros outside x, W or the split) and their stores into stage %r31. Each load
        // as wide as the rows' alignment lets it be, predicated on its first value inside the split and its row inside x or
        // W (a later load's first value counted in a temporary: no register held across the loop for it): x's 4 values of
        // the step (from %r32) in loads of xValues, W's 8 (from %r30) in loads of wBytes (16-bit codes one at a time where a
        // row is 2-byte aligned: into %c, then paired into the step's words as a wider load leaves them, the earlier code the
        // lower half).
        string Loads()
        {
            var l = new StringBuilder();
            l.AppendLine("""
                    add.u32 %r32, %r30, %r16;
                    setp.lt.u32 %p5, %r32, %r12;
                    and.pred %p5, %p5, %p2;
                    and.pred %p5, %p5, %p1;
                    mul.wide.u32 %rd12, %r32, 4;
                    add.u64 %rd12, %rd12, %rd10;
                    mov.f32 %la0, 0f00000000;
                    mov.f32 %la1, 0f00000000;
                    mov.f32 %la2, 0f00000000;
                    mov.f32 %la3, 0f00000000;
                """);
            for (int j = 0; j < 4 / xValues; j++)
            {
                // Load j's predicate: %p5 for the first; the next ones' own (%p16 ..), its first value inside the split.
                string inside = j == 0 ? "%p5" : string.Create(CultureInfo.InvariantCulture, $"%p{15 + j}");
                if (j > 0)
                {
                    l.AppendLine(CultureInfo.InvariantCulture, $"    add.u32 %r47, %r32, {j * xValues};");
                    l.AppendLine(CultureInfo.InvariantCulture, $"    setp.lt.u32 {inside}, %r47, %r12;");
                    l.AppendLine(CultureInfo.InvariantCulture, $"    and.pred {inside}, {inside}, %p2;");
                    l.AppendLine(CultureInfo.InvariantCulture, $"    and.pred {inside}, {inside}, %p1;");
                }

                string into = xValues switch
                {
                    4 => "v4.f32 {%la0, %la1, %la2, %la3}",
                    2 => string.Create(CultureInfo.InvariantCulture, $"v2.f32 {{%la{2 * j}, %la{2 * j + 1}}}"),
                    _ => string.Create(CultureInfo.InvariantCulture, $"f32 %la{j}"),
                };
                l.AppendLine(CultureInfo.InvariantCulture, $"    @{inside} ld.global.nc.{into}, {At("%rd12", 4 * j * xValues)};");
            }

            l.AppendLine("""
                    setp.lt.u32 %p6, %r30, %r12;
                    and.pred %p6, %p6, %p3;
                """);
            l.AppendLine(CultureInfo.InvariantCulture, $"    mul.wide.u32 %rd13, %r30, {codeBytes};");
            l.AppendLine("    add.u64 %rd13, %rd13, %rd11;");
            for (int v = 0; v < stepBytes / 4; v++)
            {
                l.AppendLine(CultureInfo.InvariantCulture, $"    mov.b32 %w{v}, 0;");
            }

            for (int c = 0; wBytes == 2 && c < K; c++)
            {
                l.AppendLine(CultureInfo.InvariantCulture, $"    mov.b16 %c{c}, 0;");
            }

            for (int q = 0; q < stepBytes / wBytes; q++)
            {
                // Load q's predicate: %p6 for the first; the next ones' own (%p19 ..), its first value inside the split.
                string inside = q == 0 ? "%p6" : string.Create(CultureInfo.InvariantCulture, $"%p{18 + q}");
                if (q > 0)
                {
                    l.AppendLine(CultureInfo.InvariantCulture, $"    add.u32 %r48, %r30, {q * wValues};");
                    l.AppendLine(CultureInfo.InvariantCulture, $"    setp.lt.u32 {inside}, %r48, %r12;");
                    l.AppendLine(CultureInfo.InvariantCulture, $"    and.pred {inside}, {inside}, %p3;");
                }

                string into = wBytes switch
                {
                    16 => string.Create(CultureInfo.InvariantCulture, $"v4.u32 {{%w{4 * q}, %w{4 * q + 1}, %w{4 * q + 2}, %w{4 * q + 3}}}"),
                    8 => string.Create(CultureInfo.InvariantCulture, $"v2.u32 {{%w{2 * q}, %w{2 * q + 1}}}"),
                    4 => string.Create(CultureInfo.InvariantCulture, $"u32 %w{q}"),
                    _ => string.Create(CultureInfo.InvariantCulture, $"b16 %c{q}"),
                };
                l.AppendLine(CultureInfo.InvariantCulture, $"    @{inside} ld.global.nc.{into}, [%rd13+{wBytes * q}];");
            }

            for (int v = 0; wBytes == 2 && v < stepBytes / 4; v++)
            {
                l.AppendLine(CultureInfo.InvariantCulture, $"    mov.b32 %w{v}, {{%c{2 * v}, %c{2 * v + 1}}};");
            }

            return l.ToString();
        }

        // An address operand: `register` plus `bytes` (none where 0).
        static string At(string register, int bytes) => bytes == 0 ? $"[{register}]" : string.Create(CultureInfo.InvariantCulture, $"[{register}+{bytes}]");

        string Stores()
        {
            var t = new StringBuilder();
            t.AppendLine(CultureInfo.InvariantCulture, $$"""
                    mul.lo.u32 %r34, %r31, {{K * rows * 4}};
                    add.u32 %r34, %r34, %r13;
                    add.u32 %r34, %r34, %r18;
                    @%p1 st.shared.f32 [%r34], %la0;
                    @%p1 st.shared.f32 [%r34+{{rows * 4}}], %la1;
                    @%p1 st.shared.f32 [%r34+{{2 * rows * 4}}], %la2;
                    @%p1 st.shared.f32 [%r34+{{3 * rows * 4}}], %la3;
                    mul.lo.u32 %r35, %r31, {{K * columns * codeBytes}};
                    add.u32 %r35, %r35, %r14;
                    add.u32 %r35, %r35, %r23;
                    setp.lt.u32 %p8, %r6, {{columns}};
                """);
            for (int v = 0; v < K; v++)
            {
                if (codeBytes == 4)
                {
                    t.AppendLine(CultureInfo.InvariantCulture, $"    @%p8 st.shared.b32 [%r35+{v * columns * 4}], %w{v};");
                }
                else
                {
                    // The code as stored: half v % 2 of word v / 2 (the lower half the earlier value).
                    if (v % 2 == 0)
                    {
                        t.AppendLine(CultureInfo.InvariantCulture, $"    mov.b32 {{%h0, %h1}}, %w{v / 2};");
                    }

                    t.AppendLine(CultureInfo.InvariantCulture, $"    @%p8 st.shared.b16 [%r35+{v * columns * 2}], %h{v % 2};");
                }
            }

            return t.ToString();
        }

        s.AppendLine("""
                mov.u32 %r30, %r11;
                mov.u32 %r31, 0;
                mov.u32 %r43, 0;
            """);
        s.AppendLine(Loads());
        s.AppendLine(Stores());
        s.AppendLine("""
                bar.sync 0;
            KLOOP:
                setp.ge.u32 %p10, %r30, %r12;
                @%p10 bra KEND;
                add.u32 %r30, %r30, 8;
            """);
        s.AppendLine(Loads());
        s.AppendLine(CultureInfo.InvariantCulture, $"""
                mul.lo.u32 %r36, %r31, {K * rows * 4};
                add.u32 %r36, %r36, %r25;
                mul.lo.u32 %r37, %r31, {K * columns * codeBytes};
                add.u32 %r37, %r37, %r26;
            """);
        // Each output's terms of a block of `block` values of k (block / 8 steps) summed into a fresh partial (the first
        // term's product as it), the partial added to the output's sum in float32 at the block's last step: SIMT split sums
        // (one float32 sum over k = 6144 is off by 1.4e-6 of the RMS on a real down projection; blocks of 8, 32, 64 added:
        // 5.1e-7, 2.7e-7, 2.3e-7).
        if (block > K)
        {
            s.AppendLine("    setp.eq.u32 %p13, %r43, 0;");
        }

        for (int kk = 0; kk < K; kk++)
        {
            for (int h = 0; h < halvesM; h++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"    ld.shared.v4.f32 {{%fa{4 * h}, %fa{4 * h + 1}, %fa{4 * h + 2}, %fa{4 * h + 3}}}, [%r36+{(kk * rows + h * strideM) * 4}];");
            }

            for (int h = 0; h < halvesN; h++)
            {
                s.Append(Fragment(kk, h));
            }

            for (int i = 0; i < tm; i++)
            {
                for (int j = 0; j < tn; j++)
                {
                    if (kk == 0 && block == K)
                    {
                        s.AppendLine(CultureInfo.InvariantCulture, $"    mul.rn.f32 %part{i * tn + j}, %fa{i}, %fb{j};");
                    }
                    else if (kk == 0)
                    {
                        // A block's first step (%r43 its steps so far: 0) starts its partials afresh.
                        s.AppendLine(CultureInfo.InvariantCulture, $"    @%p13 mul.rn.f32 %part{i * tn + j}, %fa{i}, %fb{j};");
                        s.AppendLine(CultureInfo.InvariantCulture, $"    @!%p13 fma.rn.f32 %part{i * tn + j}, %fa{i}, %fb{j}, %part{i * tn + j};");
                    }
                    else
                    {
                        s.AppendLine(CultureInfo.InvariantCulture, $"    fma.rn.f32 %part{i * tn + j}, %fa{i}, %fb{j}, %part{i * tn + j};");
                    }
                }
            }

            if (kk == K - 1)
            {
                // The block's partials added at its last step (block / 8 steps, or the split's last: %r30 past its end).
                string at = "";
                if (block > K)
                {
                    s.AppendLine("    add.u32 %r43, %r43, 1;");
                    s.AppendLine(CultureInfo.InvariantCulture, $"    setp.eq.u32 %p14, %r43, {block / K};");
                    s.AppendLine("    setp.ge.u32 %p15, %r30, %r12;");
                    s.AppendLine("    or.pred %p14, %p14, %p15;");
                    s.AppendLine("    @%p14 mov.u32 %r43, 0;");
                    at = "@%p14 ";
                }

                for (int c = 0; c < tm * tn; c++)
                {
                    s.AppendLine(CultureInfo.InvariantCulture, $"    {at}add.rn.f32 %acc{c}, %acc{c}, %part{c};");
                }
            }
        }

        // The next step's values into the other stage (zeros past the split: never read), then one barrier.
        s.AppendLine("    xor.b32 %r31, %r31, 1;");
        s.AppendLine(Stores());
        s.AppendLine("""
                bar.sync 0;
                bra KLOOP;
            KEND:
            """);

        // The outputs: rows m0 + h·strideM + ty·4 + r, columns n0 + g·strideN + tx·4 .. + 3 (each where inside n).
        for (int i = 0; i < tm; i++)
        {
            int h = i / 4, r = i % 4;
            s.AppendLine(CultureInfo.InvariantCulture, $"""
                    shl.b32 %r38, %r8, 2;
                    add.u32 %r38, %r38, %r9;
                    add.u32 %r38, %r38, {h * strideM + r};
                    setp.ge.u32 %p11, %r38, %r1;
                    @%p11 bra STORED{i};
                    mul.wide.u32 %rd20, %r38, %r2;
                    shl.b64 %rd20, %rd20, 2;
                    add.u64 %rd20, %rd20, %rd3;
                """);
            for (int g = 0; g < halvesN; g++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"""
                        shl.b32 %r39, %r7, 2;
                        add.u32 %r39, %r39, %r10;
                        add.u32 %r39, %r39, {g * strideN};
                        mul.wide.u32 %rd21, %r39, 4;
                        add.u64 %rd21, %rd21, %rd20;
                    """);
                for (int j = 0; j < 4; j++)
                {
                    s.AppendLine(CultureInfo.InvariantCulture, $"""
                            add.u32 %r42, %r39, {j};
                            setp.lt.u32 %p12, %r42, %r2;
                            @%p12 st.global.f32 [%rd21+{4 * j}], %acc{i * tn + 4 * g + j};
                        """);
                }
            }

            s.AppendLine(CultureInfo.InvariantCulture, $"STORED{i}:");
        }

        s.AppendLine("""
                ret;
            }
            """);
        sb.AppendLine(s.ToString());
    }
}
