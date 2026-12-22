// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;

namespace Idrak.Gpu.Cuda;

// The register-tiled float32 product (an inference pass's float32 weights: y [m, n] = x [m, k] · W [k, n], both row-major,
// k and n whole fours on 16 bytes): a block of 256 threads takes a tile of Rows × Columns outputs, each thread TM × TN of
// them (two float4 halves where 8: rows ty·4 .. ty·4 + 3 and the same Rows / 2 further, columns alike, so a warp's shared
// reads fall in distinct banks); k in steps of 8, the next step's x and W loaded into registers (one float4 each a thread)
// while this step's are multiplied from shared memory, then stored into the other of two stages: one barrier a step.
// x is stored transposed in shared memory ([k][row]), W as it lies ([k][column]), so a thread reads its rows' and columns'
// values of a k as float4s. Each output adds its k terms in k's order (fma.rn, x's value times W's), as gemm128_f32 and
// gemm64_f32 do: the same bits where k is not split. k split over the grid's z (p_per values a split, a multiple of 8):
// each split's sums into its own [m, n] (p_mn floats apart), added in split order afterwards; unsplit, the output
// (with p_beta: y = y · beta + sum, as gemm128_f32).
internal static partial class PtxKernels
{
    // Four consecutive values of a per-element type at `address` (a register, 4 · bytes aligned) into %lb0 .. %lb3: their
    // codes loaded at once as stored (one, two or four words into %eq), each code's bits put in %eb as the type's element
    // load gives them (a signed one's sign extended) and made float32 by its element read; every instruction under `guard`.
    private static string StoredFours(ElementGain read, string address, string guard)
    {
        var inv = CultureInfo.InvariantCulture;
        var b = new StringBuilder();
        b.AppendLine(read.Bytes switch
        {
            1 => string.Create(inv, $"{guard}ld.global.nc.u32 %eq0, [{address}];"),
            2 => string.Create(inv, $"{guard}ld.global.nc.v2.u32 {{%eq0, %eq1}}, [{address}];"),
            _ => string.Create(inv, $"{guard}ld.global.nc.v4.u32 {{%eq0, %eq1, %eq2, %eq3}}, [{address}];"),
        });
        string extract = read.Read == DescribedPlan.Read.Signed ? "bfe.s32" : "bfe.u32";
        for (int v = 0; v < 4; v++)
        {
            b.AppendLine(read.Bytes switch
            {
                1 => string.Create(inv, $"{guard}{extract} %eb, %eq0, {8 * v}, 8;"),
                2 => string.Create(inv, $"{guard}{extract} %eb, %eq{v / 2}, {16 * (v % 2)}, 16;"),
                _ => string.Create(inv, $"{guard}mov.b32 %eb, %eq{v};"),
            });
            b.Append(ElementValue(read, $"%lb{v}", guard));
        }

        return b.ToString().TrimEnd();
    }

    /// <summary>The register-tiled float32 product's tile shapes (rows of x, columns of W a block of 256 threads), measured per shape.</summary>
    internal static readonly (int Rows, int Columns)[] GemmTiles = [(128, 128), (128, 64), (64, 128), (64, 64)];

    /// <summary>The kernel of tile shape <paramref name="shape"/> (GemmTiles).</summary>
    internal static string GemmTiledName(int shape) => string.Create(CultureInfo.InvariantCulture, $"gemmt_{GemmTiles[shape].Rows}x{GemmTiles[shape].Columns}_f32");

    /// <summary>The module of the register-tiled float32 product's kernels, one a tile shape.</summary>
    internal static (string[] Names, string Source) GemmTiledModule(PtxHeader header)
    {
        var sb = new StringBuilder($".version {header.Version("6.0")}\n.target {header.Target("sm_50")}\n.address_size 64\n\n");
        var names = new string[GemmTiles.Length];
        for (int shape = 0; shape < GemmTiles.Length; shape++)
        {
            names[shape] = GemmTiledName(shape);
            GemmTiled(sb, shape);
        }

        return (names, sb.ToString());
    }

    // With `storedW` (the stored operands' module, PtxKernels.StoredOperands): W kept as stored in a per-element type (rows of
    // n values at its bytes, n whole fours), a thread's four values of a step loaded at once as stored (4, 8 or 16 bytes)
    // and each made float32 by its element read before it is staged, never a wider copy; the sums the same terms in the same
    // order (the gradient kernel's and matmul_stored_f32's bits where k is not split).
    private static void GemmTiled(StringBuilder sb, int shape, ElementGain? storedW = null)
    {
        const int K = 8, Threads = 256;
        var (rows, columns) = GemmTiles[shape];
        int tm = rows / 16, tn = columns / 16, halvesM = tm / 4, halvesN = tn / 4, strideM = rows / halvesM, strideN = columns / halvesN;
        string name = GemmTiledName(shape);
        string storedRegisters = storedW is { } held ? "\n    .reg .b32 %eq<4>;\n" + StoredRegisters(held) : "";
        string wScale = storedW is { } scaled ? string.Create(CultureInfo.InvariantCulture, $"mul.lo.u64 %rd11, %rd11, {scaled.Bytes};") : "shl.b64 %rd11, %rd11, 2;";
        string wRowScale = storedW is { } rowScaled ? string.Create(CultureInfo.InvariantCulture, $"mul.lo.u64 %rd13, %rd13, {rowScaled.Bytes};") : "shl.b64 %rd13, %rd13, 2;";
        string wLoad = storedW is { } element ? StoredFours(element, "%rd13", "@%p6 ") : "@%p6 ld.global.nc.v4.f32 {%lb0, %lb1, %lb2, %lb3}, [%rd13];";
        var s = new StringBuilder();
        s.AppendLine(CultureInfo.InvariantCulture, $$"""
            .visible .entry {{name}}(
                .param .u64 p_a, .param .u64 p_b, .param .u64 p_c,
                .param .u32 p_m, .param .u32 p_n, .param .u32 p_k, .param .f32 p_beta, .param .u32 p_per, .param .u64 p_mn
            )
            .maxntid {{Threads}}, 1, 1
            {{EntryOpen()}}
                .reg .pred %p<16>;
                .reg .f32 %acc<{{tm * tn}}>;
                .reg .f32 %fa<{{tm}}>;
                .reg .f32 %fb<{{tn}}>;
                .reg .f32 %la<4>;
                .reg .f32 %lb<4>;
                .reg .f32 %f<8>;
                .reg .f32 %beta;
                .reg .b32 %r<48>;
                .reg .b64 %rd<32>;{{storedRegisters}}
                .shared .align 16 .f32 {{name}}_as[{{2 * K * rows}}];
                .shared .align 16 .f32 {{name}}_bs[{{2 * K * columns}}];
                ld.param.u64 %rd1, [p_a];
                ld.param.u64 %rd2, [p_b];
                ld.param.u64 %rd3, [p_c];
                cvta.to.global.u64 %rd1, %rd1;
                cvta.to.global.u64 %rd2, %rd2;
                cvta.to.global.u64 %rd3, %rd3;
                ld.param.u32 %r1, [p_m];
                ld.param.u32 %r2, [p_n];
                ld.param.u32 %r3, [p_k];
                ld.param.f32 %beta, [p_beta];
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
                setp.ne.f32 %p7, %beta, 0f00000000;
                setp.ne.u64 %p9, %rd4, 0;
                @%p9 setp.ne.u32 %p7, %r40, %r40;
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
                and.pred %p1, %p1, %p2;
                mul.wide.u32 %rd10, %r17, %r3;
                shl.b64 %rd10, %rd10, 2;
                add.u64 %rd10, %rd10, %rd1;
                // its shared offset: [4 (tid % 2) + i][row]
                mul.lo.u32 %r18, %r16, {{rows * 4}};
                shl.b32 %r19, %r15, 2;
                add.u32 %r18, %r18, %r19;
                // W's load: k row tid / (columns / 4) of the step, columns 4 (tid % (columns / 4)) .. + 3 (threads below columns · 2).
                setp.lt.u32 %p3, %r6, {{columns * 2}};
                shr.u32 %r20, %r6, {{(int)Math.Log2(columns / 4)}};
                and.b32 %r21, %r6, {{columns / 4 - 1}};
                shl.b32 %r21, %r21, 2;
                add.u32 %r22, %r10, %r21;
                setp.lt.u32 %p4, %r22, %r2;
                and.pred %p3, %p3, %p4;
                cvt.u64.u32 %rd11, %r22;
                {{wScale}}
                add.u64 %rd11, %rd11, %rd2;
                // its shared offset: [k row][column]
                mul.lo.u32 %r23, %r20, {{columns * 4}};
                shl.b32 %r24, %r21, 2;
                add.u32 %r23, %r23, %r24;
                // This thread's fragments: x's rows ty·4 (+ rows / 2), W's columns tx·4 (+ columns / 2).
                shl.b32 %r25, %r8, 4;
                add.u32 %r25, %r25, %r13;
                shl.b32 %r26, %r7, 4;
                add.u32 %r26, %r26, %r14;
            """);
        for (int i = 0; i < tm * tn; i++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"    mov.f32 %acc{i}, 0f00000000;");
        }

        // A step's loads at k %r30 (into %la, %lb; zeros outside x, W or the split) and their stores into stage %r31. x's
        // loads are held to the rows of x (%p2) as well as to the loading threads (%p1).
        string Loads() => $$"""
                add.u32 %r32, %r30, %r16;
                setp.lt.u32 %p5, %r32, %r12;
                and.pred %p5, %p5, %p2;{{"\n"}}    and.pred %p5, %p5, %p1;
                mul.wide.u32 %rd12, %r32, 4;
                add.u64 %rd12, %rd12, %rd10;
                mov.f32 %la0, 0f00000000;
                mov.f32 %la1, 0f00000000;
                mov.f32 %la2, 0f00000000;
                mov.f32 %la3, 0f00000000;
                @%p5 ld.global.nc.v4.f32 {%la0, %la1, %la2, %la3}, [%rd12];
                add.u32 %r33, %r30, %r20;
                setp.lt.u32 %p6, %r33, %r12;
                and.pred %p6, %p6, %p3;
                mul.wide.u32 %rd13, %r33, %r2;
                {{wRowScale}}
                add.u64 %rd13, %rd13, %rd11;
                mov.f32 %lb0, 0f00000000;
                mov.f32 %lb1, 0f00000000;
                mov.f32 %lb2, 0f00000000;
                mov.f32 %lb3, 0f00000000;
                {{wLoad}}
            """;

        string Stores() => string.Create(CultureInfo.InvariantCulture, $$"""
                mul.lo.u32 %r34, %r31, {{K * rows * 4}};
                add.u32 %r34, %r34, %r13;
                add.u32 %r34, %r34, %r18;
                @%p1 st.shared.f32 [%r34], %la0;
                @%p1 st.shared.f32 [%r34+{{rows * 4}}], %la1;
                @%p1 st.shared.f32 [%r34+{{2 * rows * 4}}], %la2;
                @%p1 st.shared.f32 [%r34+{{3 * rows * 4}}], %la3;
                mul.lo.u32 %r35, %r31, {{K * columns * 4}};
                add.u32 %r35, %r35, %r14;
                add.u32 %r35, %r35, %r23;
                setp.lt.u32 %p8, %r6, {{columns * 2}};
                @%p8 st.shared.v4.f32 [%r35], {%lb0, %lb1, %lb2, %lb3};
            """);

        // x's loads are made by the threads below rows · 2 whatever the row (its zeros where the row is past m).
        s.AppendLine(CultureInfo.InvariantCulture, $"""
                setp.lt.u32 %p1, %r6, {rows * 2};
                setp.lt.u32 %p2, %r17, %r1;
                mov.u32 %r30, %r11;
                mov.u32 %r31, 0;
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
                mul.lo.u32 %r37, %r31, {K * columns * 4};
                add.u32 %r37, %r37, %r26;
            """);
        for (int kk = 0; kk < K; kk++)
        {
            for (int h = 0; h < halvesM; h++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"    ld.shared.v4.f32 {{%fa{4 * h}, %fa{4 * h + 1}, %fa{4 * h + 2}, %fa{4 * h + 3}}}, [%r36+{(kk * rows + h * strideM) * 4}];");
            }

            for (int h = 0; h < halvesN; h++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"    ld.shared.v4.f32 {{%fb{4 * h}, %fb{4 * h + 1}, %fb{4 * h + 2}, %fb{4 * h + 3}}}, [%r37+{(kk * columns + h * strideN) * 4}];");
            }

            for (int i = 0; i < tm; i++)
            {
                for (int j = 0; j < tn; j++)
                {
                    s.AppendLine(CultureInfo.InvariantCulture, $"    fma.rn.f32 %acc{i * tn + j}, %fa{i}, %fb{j}, %acc{i * tn + j};");
                }
            }
        }

        // The next step's values into the other stage (zeros past the split: never read), then one barrier.
        s.AppendLine("""
                xor.b32 %r31, %r31, 1;
            """);
        s.AppendLine(Stores());
        s.AppendLine("""
                bar.sync 0;
                bra KLOOP;
            KEND:
            """);

        // The outputs: rows m0 + h·strideM + ty·4 + r, columns n0 + g·strideN + tx·4 .. + 3 (whole fours of n).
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
                        setp.lt.u32 %p12, %r39, %r2;
                        and.pred %p13, %p12, %p7;
                        mul.wide.u32 %rd21, %r39, 4;
                        add.u64 %rd21, %rd21, %rd20;
                    """);
                for (int j = 0; j < 4; j++)
                {
                    int a = i * tn + 4 * g + j;
                    s.AppendLine(CultureInfo.InvariantCulture, $"""
                            @%p13 ld.global.f32 %f{j}, [%rd21+{4 * j}];
                            @%p13 fma.rn.f32 %acc{a}, %f{j}, %beta, %acc{a};
                        """);
                }

                int b = i * tn + 4 * g;
                s.AppendLine(CultureInfo.InvariantCulture, $"    @%p12 st.global.v4.f32 [%rd21], {{%acc{b}, %acc{b + 1}, %acc{b + 2}, %acc{b + 3}}};");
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
