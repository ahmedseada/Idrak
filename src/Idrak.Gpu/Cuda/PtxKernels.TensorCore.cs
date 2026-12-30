// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;

namespace Idrak.Gpu.Cuda;

/// <summary>
/// Tensor-core matrix multiplies (PTX target <see cref="TensorCoreTarget"/>, which the bfloat16 <c>mma.sync</c> and
/// <c>ldmatrix</c> they use need), in a module of their own so a device below that target still loads the main one. A
/// device loads them when the compute capability it reports reaches the target the module declares, never by a list of
/// cards. Inputs and outputs are float32 like every other kernel: tiles are rounded to bfloat16
/// as they are copied to shared memory, multiplied with <c>mma.sync.m16n8k16</c> and summed in float32 (what PyTorch's
/// bfloat16 autocast does, without the separate cast kernels and copies). The float16 products (…_f16_f32, for
/// MatMulPrecision.Float16) first multiply each row of op(a) and each column of op(b) by the power of two that brings its
/// largest magnitude into [2^14, 2^15) (line_shifts_*: exact, as Vulkan's 16-bit float products do), round the tiles to
/// IEEE halves, multiply on the float16 tensor cores, sum in float32 and divide the outputs by the same powers: no value
/// overflows a half, and only values below 2^-29 of their row's (or column's) largest lose bits.
/// </summary>
internal static partial class PtxKernels
{
    /// <summary>Output tile edge of the tensor-core GEMM (128 × 128 per block of 256 threads, 32 k per stage).</summary>
    public const int TensorTile = 128;

    /// <summary>Threads per tensor-core GEMM block.</summary>
    public const int TensorThreads = 256;

    /// <summary>
    /// The rows of the tall tile, which the products over stored rows may take: twice the threads and twice the rows, so each
    /// stored value is read and decoded once for 256 rows of the input, not for 128.
    /// </summary>
    public const int TallTile = 2 * TensorTile;

    /// <summary>The shared memory a block of tall tiles takes, at launch: two stages of the input's tile and the weight's.</summary>
    public const int TallShared = 2 * (TallTile / TensorTile + 1) * StageBytes;

    /// <summary>The threads of a block whose tile has <paramref name="rows"/> rows.</summary>
    public static int TensorThreadsOf(int rows) => rows > TensorTile ? rows / TensorTile * TensorThreads : TensorThreads;

    internal const int TensorK = 32;

    /// <summary>
    /// The PTX target the bfloat16 tensor-core modules declare (<c>.target</c>; the span and flash attention modules too):
    /// what their <c>mma.sync</c> bfloat16 shapes and <c>ldmatrix</c> need, as the PTX ISA defines them.
    /// </summary>
    internal const string TensorCoreTarget = "sm_80";

    /// <summary>The PTX target the fp8 (e4m3) product module declares: what its e4m3 <c>mma.sync</c> needs.</summary>
    internal const string Float8Target = "sm_89";

    /// <summary>
    /// The compute capability a PTX target names, as one number ("sm_89" → 89, "sm_90a" → 90), or -1 when the text is not
    /// "sm_" followed by digits.
    /// </summary>
    internal static int TargetNumber(ReadOnlySpan<char> target)
    {
        if (!target.StartsWith("sm_", StringComparison.Ordinal))
        {
            return -1;
        }

        int end = SkipDigits(target, 3);
        return end > 3 && int.TryParse(target[3..end], NumberStyles.None, CultureInfo.InvariantCulture, out int number) ? number : -1;
    }

    /// <summary>The target a module's PTX declares (the word after <c>.target</c>), or an empty span when it declares none.</summary>
    internal static ReadOnlySpan<char> DeclaredTarget(string source)
    {
        int at = source.AsSpan().IndexOf(".target", StringComparison.Ordinal);
        if (at < 0)
        {
            return [];
        }

        int start = SkipWhiteSpace(source, at + ".target".Length);
        return source.AsSpan(start, SkipWord(source, start) - start);
    }

    // Shared-memory row strides in bytes (bfloat16 rows padded by 8 elements, so ldmatrix's eight 16-byte row reads
    // fall in distinct banks): tiles 32 wide (k contiguous) and 128 wide (m or n contiguous).
    private const int NarrowStride = (TensorK + 8) * 2, WideStride = (TensorTile + 8) * 2;
    private const int StageBytes = TensorTile * NarrowStride;           // the larger of 128 × 80 and 32 × 272

    /// <summary>
    /// The tensor-core modules (PTX 7.0, sm_80), loaded separately so a GPU driver that rejects one still gets the others:
    /// products (gemm_tc_{a}{b}_f32 with a / b = n (as stored) or t (transposed), plus the GELU and GELU-gradient
    /// epilogue variants), flash attention for head sizes 64 and 128, and the attention backward's row sums.
    /// </summary>
    public static IReadOnlyList<(string Name, string[] Kernels, string Source)> TensorCoreModules => LazyTensorCoreModules.Value;

    private static readonly Lazy<IReadOnlyList<(string Name, string[] Kernels, string Source)>> LazyTensorCoreModules = new(() =>
    [
        Module("products", sb =>
        {
            foreach (bool ta in new[] { false, true })
            {
                foreach (bool tb in new[] { false, true })
                {
                    TensorCoreGemm(sb, ta, tb, 0);
                }
            }

            TensorCoreGemm(sb, false, false, 1);
            TensorCoreGemm(sb, false, true, 2);
            TensorCoreGemm(sb, false, false, 0, packed: 1);
            TensorCoreGemm(sb, false, false, 0, packed: 2);
            TensorCoreGemm(sb, false, false, 0, packed: 3);
            TensorCoreGemm(sb, false, false, 0, packed: 1, multi: true);
            TensorCoreGemm(sb, false, false, 0, packed: 2, multi: true);
            TensorCoreGemm(sb, false, false, 0, packed: 3, multi: true);
            foreach (int packed in new[] { 1, 2, 3 })
            {
                TensorCoreGemm(sb, false, false, 0, packed: packed, tileM: 64);
                TensorCoreGemm(sb, false, false, 0, packed: packed, multi: true, tileM: 64);
            }

            // Float16 operands (MatMulPrecision.Float16), each line scaled by a power of two first (line_shifts_*).
            foreach (bool ta in new[] { false, true })
            {
                foreach (bool tb in new[] { false, true })
                {
                    TensorCoreGemm(sb, ta, tb, 0, half: true);
                }
            }

            LineShifts(sb, contiguous: true);
            LineShifts(sb, contiguous: false);

            // LoRA: the adapter's low-rank term as one more k step of the product (…_lr_f32).
            TensorCoreGemm(sb, false, false, 0, lowRank: true);
            TensorCoreGemm(sb, false, true, 0, lowRank: true);
            foreach (int stored in new[] { 1, 2, 3, 4 })
            {
                TensorCoreGemm(sb, false, true, 0, lowRank: true, storedB: stored);     // dx = g · Wᵀ (+ dt · Aᵀ) over packed weights
            }

            TensorCoreGemm(sb, false, false, 0, packed: 4);
            foreach (int packed in new[] { 2, 3 })
            {
                TensorCoreGemm(sb, false, false, 0, packed: packed, lowRank: true);
                TensorCoreGemm(sb, false, false, 0, packed: packed, multi: true, lowRank: true);
            }
        }),
        Module("rounded operands", RoundPanels),
        Module("attention d64", sb => { FlashForward(sb, 64); FlashBackwardQ(sb, 64); FlashBackwardKv(sb, 64); }),
        Module("attention d128", sb => { FlashForward(sb, 128); FlashBackwardQ(sb, 128); FlashBackwardKv(sb, 128); }),
        Module("attention row sums", FlashDelta),
        Module("int8 products", sb => BuildEightBit(sb, fp8: false)),
        Module("fp8 products", sb => BuildEightBit(sb, fp8: true), version: "8.4", target: Float8Target),
        // Prompt-sized products over bfloat16 weights with more in the epilogue (Backend.PackedMatMulEpilogue): GELU of the
        // biased product (an encoder's first feed-forward projection) and the residual added after the bias (its output
        // projections).
        Module("product epilogues", sb =>
        {
            foreach (int tileM in new[] { TensorTile, 64 })
            {
                TensorCoreGemm(sb, false, false, 1, packed: 3, tileM: tileM);
                TensorCoreGemm(sb, false, false, 0, packed: 3, tileM: tileM, residual: true);
            }
        }),
    ]);

    private static (string Name, string[] Kernels, string Source) Module(string name, Action<StringBuilder> build, string version = "7.0", string target = TensorCoreTarget)
    {
        var sb = new StringBuilder();
        sb.AppendLine($".version {version}");
        sb.AppendLine($".target {target}");
        sb.AppendLine(".address_size 64");
        sb.AppendLine();
        build(sb);
        string source = sb.ToString();
        return (name, KernelNames(source), source);
    }

    /// <summary>Every tensor-core kernel.</summary>
    public static string[] TensorCoreNames => [.. TensorCoreModules.SelectMany(m => m.Kernels)];

    /// <summary>All tensor-core modules' PTX (for dumps and signature checks).</summary>
    public static string TensorCoreSource => string.Concat(TensorCoreModules.Select(m => m.Source));

    private static readonly Lazy<IReadOnlyDictionary<string, int>> LazyTensorCoreParameterCounts = new(() => ParameterCountsOf(TensorCoreSource));

    /// <summary>Parameters each tensor-core kernel declares.</summary>
    public static IReadOnlyDictionary<string, int> TensorCoreParameterCounts => LazyTensorCoreParameterCounts.Value;

    /// <summary>The product kernel for the layouts and epilogue (null when there is no such variant).</summary>
    public static string? GemmKernel(bool transA, bool transB, GemmEpilogue epilogue) => epilogue switch
    {
        GemmEpilogue.None => $"gemm_tc_{(transA ? 't' : 'n')}{(transB ? 't' : 'n')}_f32",
        GemmEpilogue.Gelu when !transA && !transB => "gemm_tc_nn_gelu_f32",
        GemmEpilogue.GeluGradient when !transA && transB => "gemm_tc_nt_gelugrad_f32",
        _ => null,
    };

    // One operand's tile as it is read from global memory: `outer` rows of `width` contiguous floats (the stored layout),
    // copied to shared memory in the same orientation. A as stored [m, k] is 128 rows of 32 k; transposed ([k, m]) 32
    // rows of 128 m. B as stored [k, n] is 32 rows of 128 n; transposed ([n, k]) 128 rows of 32 k.
    private sealed record TileLoad(string Name, bool KIsOuter, int Width, string OuterLimit, string InnerLimit, string Tile, int Rows = TensorTile,
        int Threads = TensorThreads)
    {
        public int PairsPerRow => Width / 2;
        public int RowStep => 2 * Threads / Width;                        // rows between one thread's successive pairs
        public int Pairs => Rows * TensorK / 2 / Threads;                 // 8 pairs per thread (4 for a 64-row A tile)
        public int Stride => Width == TensorK ? NarrowStride : WideStride;
    }

    // GELU (tanh approximation, as gelu_f32): %t0 = x², %t5 = tanh(√(2/π) (x + 0.044715 x³)); uses %t0-%t5.
    private static string GeluTerms(string x) => $"""
            mul.f32 %t0, {x}, {x};
            mul.f32 %t1, %t0, {x};
            fma.rn.f32 %t2, %t1, {F(0.044715f)}, {x};
            mul.f32 %t2, %t2, {F(0.7978845608f)};
            mul.f32 %t3, %t2, {F(2.8853900817779268f)};
            ex2.approx.ftz.f32 %t3, %t3;
            add.f32 %t3, %t3, 0f3F800000;
            rcp.rn.f32 %t4, %t3;
            fma.rn.f32 %t5, %t4, 0fC0000000, 0f3F800000;
        """;

    // mode (compile time): 0 plain, 1 GELU (aux = pre-activations when given), 2 GELU gradient (· gelu'(aux)).
    // packed (nn, mode 0 only): 1 = int8 weights (4 per word, per-column scales in p_aux, applied in the epilogue),
    // 2 = 4-bit weights (8 per word, scales per 32 rows and column in p_aux, applied as the tile is unpacked), 3 = bfloat16
    // weights (2 per word), 4 = IEEE half weights (2 per word); ldb is then the row length in words. The weights are unpacked
    // into the bfloat16 tile.
    //
    // multi (packed, …_multi_f32): up to three products of the same input (queries/keys/values, gate/up), each with its
    // own weights, scales and output: p_b/p_c/p_aux/p_n for the first, then p_b1… and p_b2… (p_n2 = 0 for two). Column
    // tiles of product 0 come first, then 1, then 2 (widths multiples of 128); ldb and ldc follow each product's width.
    //
    // tileM 64 (packed, …_m64_f32): 64-row tiles for prompts whose last 128-row tile would be mostly empty (180 rows: 192
    // computed instead of 256); the 8 warps take 32 × 32 each instead of 64 × 32.
    //
    // stored.Panels (`code`, bfloat16): op(a) comes rounded and in the order its tiles are read (round_panels_bf16), p_lda its rows.
    //
    // tileM 256 (`code`): the tall tile, 512 threads, whose shared memory comes at launch; the first 256 threads decode.
    //
    // lowRank (A as stored, mode 0, 128-row tiles, not int8, …_lr_f32): c = beta·c + a·b + u·v, a LoRA adapter's term
    // added as one more k step of at most 32: u [m, r] (p_u, rows of r floats), v [r, n] (b as stored; rows of n floats)
    // or [n, r] (b transposed), r = p_r ≤ 32; multi takes p_u1 / p_v1 and p_u2 / p_v2 for its other products. p_u = 0
    // skips the term. With split k only block z = 0 adds it.
    //
    // residual (mode 0, plain or bfloat16 weights, …_res_f32): the epilogue adds p_aux (c's layout) after the bias,
    // c = beta·c + (acc + bias) + aux; with split k once, after the splits' ordered sum, as the bias.
    //
    // Split k (mode 0; see EmitTensorEpilogue): p_ws, a workspace of one partial tile per block (gridDim.z × the grid's
    // tiles × tileM × 128 floats), and p_cnt, one zeroed counter per output tile (left zero again); both 0 without a split.
    //
    // storedB (B transposed, …_nt_bf16w_lr_f32 and the like; numbered as `packed`): B is a packed weight W [n][k] as its format
    // stores it (its values along k; ldb = words per row): dx = g · Wᵀ reads the weight as stored, with no float copy. A
    // bfloat16 weight's word is a thread's pair of k, copied to shared memory as it is (the tile holds bfloat16 pairs
    // anyway); the others' values are widened to float32, times their scale (p_aux: int8 one per value of k, int4 per 32
    // rows and value of k), and rounded as a float operand's are.
    //
    // stored (PtxKernels.Stored.cs, StoredTensor; mode 0, A as stored, B's layout either way): B is a matrix kept as an
    // element type's stored rows W [n][k], decoded in the thread that rounds it into the bfloat16 tile. y = x · W reads it as
    // B transposed (each thread 16 values along k of one stored row), dx = g · Wᵀ as B stored (16 columns of one).
    private static void TensorCoreGemm(StringBuilder sb, bool ta, bool tb, int mode, int packed = 0, bool multi = false, int tileM = TensorTile,
        bool lowRank = false, int storedB = 0, bool residual = false, bool half = false, PtxBlockCode? code = null, StoredSource stored = default)
    {
        if (code is not null && (ta || mode != 0 || packed != 0 || multi || lowRank || storedB != 0 || residual))
        {
            throw new ArgumentException("The products over stored rows take A as stored, no epilogue, no other packing and no low-rank stage.");
        }

        if (half && (mode != 0 || packed != 0 || multi || tileM != TensorTile && code is null || lowRank || storedB != 0 || residual))
        {
            throw new ArgumentException("The float16 products take float operands as stored or transposed, with no epilogue, packing or low-rank stage.");
        }

        if (residual && (mode != 0 || packed is 1 or 2 || multi || lowRank))
        {
            throw new ArgumentException("The residual reads p_aux: mode 0, no int8 or 4-bit scales there, one product, no low-rank stage.");
        }

        if (lowRank && (ta || mode != 0 || packed == 1 || tileM != TensorTile))
        {
            throw new ArgumentException("The low-rank stage needs A as stored, no epilogue, no int8 column scales and 128-row tiles.");
        }

        if (storedB != 0 && (!tb || ta || mode != 0 || packed != 0 || multi))
        {
            throw new ArgumentException("A packed B as stored needs B transposed, A as stored, no epilogue and no other packing.");
        }

        string name = code is not null ? StoredEntry : $"gemm_tc_{(ta ? 't' : 'n')}{(tb ? 't' : 'n')}{mode switch { 1 => "_gelu", 2 => "_gelugrad", _ => "" }}"
                      + $"{(packed | storedB) switch { 1 => "_int8w", 2 => "_int4w", 3 => "_bf16w", 4 => "_f16w", _ => "" }}{(multi ? "_multi" : "")}{(tileM == 64 ? "_m64" : "")}{(residual ? "_res" : "")}{(lowRank ? "_lr" : "")}{(half ? "_f16" : "")}_f32";
        bool tall = tileM > TensorTile;
        int threads = TensorThreadsOf(tileM), rowWarps = threads / 128;                                    // four warps share a row of 128 columns
        int mts = tileM / 16 / rowWarps, warpRowShift = (int)Math.Log2(16 * mts);                          // m16 slices per warp; the warp's first row
        int stageBytes = tall ? TallShared / 2 : StageBytes;                                               // from a tile's stage to its other one
        int cpw = packed switch { 1 => 4, 2 => 8, _ => 2 }, tileWords = TensorTile / cpw, wordRows = TensorThreads / tileWords;
        int wordsPerThread = TensorK * tileWords / TensorThreads;
        // Registers: %rd1..3 = a, b, c; %r1..3 = m, n, k; %r9 / %r10 = the tile's first row / column.
        var a = new TileLoad("a", KIsOuter: ta, Width: ta ? TensorTile : TensorK, OuterLimit: ta ? "%r3" : "%r1", InnerLimit: ta ? "%r1" : "%r3", Tile: "%r9",
            Rows: ta ? TensorTile : tileM, threads);
        var b = new TileLoad("b", KIsOuter: !tb, Width: tb ? TensorK : TensorTile, OuterLimit: tb ? "%r2" : "%r3", InnerLimit: tb ? "%r3" : "%r2", Tile: "%r10", Threads: threads);
        var s = new StringBuilder();
        s.AppendLine(CultureInfo.InvariantCulture, $$"""
            .visible .entry {{name}}(
                .param .u64 p_a, .param .u64 p_b, .param .u64 p_c,
                .param .u32 p_m, .param .u32 p_n, .param .u32 p_k, .param .f32 p_beta,
                .param .u64 p_sa, .param .u64 p_sb, .param .u64 p_sc, .param .u64 p_bias,
                .param .u32 p_lda, .param .u32 p_ldb, .param .u32 p_ldc, .param .u64 p_aux{{(multi ? """
                ,
                                .param .u64 p_b1, .param .u64 p_c1, .param .u64 p_aux1, .param .u32 p_n1,
                                .param .u64 p_b2, .param .u64 p_c2, .param .u64 p_aux2, .param .u32 p_n2
                """ : "")}}{{(lowRank ? """
                ,
                                .param .u64 p_u, .param .u64 p_v, .param .u32 p_r
                """ : "")}}{{(lowRank && multi ? """
                ,
                                .param .u64 p_u1, .param .u64 p_v1, .param .u64 p_u2, .param .u64 p_v2
                """ : "")}}{{(half ? """
                ,
                                .param .u64 p_rowshift, .param .u64 p_colshift
                """ : "")}}{{(code is not null ? """
                ,
                                .param .u64 p_rowbytes, .param .u64 p_scales, .param .u64 p_zeros, .param .u32 p_blockrows, .param .u32 p_scalecolumns
                """ : "")}}{{(mode == 0 ? """
                ,
                                .param .u64 p_ws, .param .u64 p_cnt
                """ : "")}}
            ){{(tall ? $"\n.maxntid {threads}, 1, 1" : "")}}
            {
                .reg .pred %p<16>;
                .reg .u64 %rdaux;
                .reg .pred %pm0;
                .reg .pred %pbeta, %peven, %qnot;
                .reg .pred %q<12>;
                .reg .f32 %e<8>;
                .reg .f32 %h<8>;
                .reg .f32 %t<8>;
                .reg .f32 %bias<8>;
                .reg .pred %pbias, %paux, %psplit, %pz0;
                .reg .b32 %gw<8>;
                .reg .b16 %gh<2>;
                .reg .f32 %gs<16>;
                .reg .f32 %gx<8>;
                .reg .f32 %c<64>;
                .reg .b32 %fa<16>;
                .reg .b32 %fb<8>;
                .reg .f32 %ga<16>;
                .reg .f32 %gb<16>;
                .reg .f32 %f<4>;
                .reg .f32 %beta;
                .reg .b32 %r<64>;
                .reg .b64 %rd<32>;
                .reg .b32 %lr<8>;
                .reg .b64 %lrd<8>;
                .reg .pred %plr;{{(half ? """

                                .reg .f32 %ha<8>;
                                .reg .f32 %hb<8>;
                                .reg .b32 %hr<20>;
                                .reg .b64 %hrd<4>;
                                .reg .pred %hp;
                """ : "")}}{{(code is null ? "" : "\n" + StoredDeclarations)}}
                {{(tall ? "" : $".shared .align 16 .b8 {name}_as[{2 * StageBytes}];\n    .shared .align 16 .b8 {name}_bs[{2 * StageBytes}];")}}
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
                setp.ne.f32 %pbeta, %beta, 0f00000000;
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
                mov.u32 %r4, %tid.x;
                and.b32 %r5, %r4, 31;
                shr.u32 %r6, %r4, 5;
                and.b32 %r7, %r6, {{rowWarps - 1}};
                shr.u32 %r8, %r6, {{(int)Math.Log2(rowWarps)}};
                // Tile order grouped by 8 row tiles (blocks that run together share B's column tiles in L2): linear
                // block b, group of 8*gx blocks, row tile first + b % size, column tile (b % (8*gx)) / size.
                mov.u32 %r50, %nctaid.x;
                mov.u32 %r51, %nctaid.y;
                mov.u32 %r52, %ctaid.y;
                mov.u32 %r53, %ctaid.x;
                mad.lo.u32 %r52, %r52, %r50, %r53;
                shl.b32 %r54, %r50, 3;
                div.u32 %r55, %r52, %r54;
                shl.b32 %r55, %r55, 3;
                sub.u32 %r56, %r51, %r55;
                min.u32 %r56, %r56, 8;
                rem.u32 %r57, %r52, %r54;
                rem.u32 %r9, %r57, %r56;
                add.u32 %r9, %r9, %r55;
                div.u32 %r10, %r57, %r56;
                shl.b32 %r9, %r9, {{(int)Math.Log2(tileM)}};
                shl.b32 %r10, %r10, 7;
                mov.u32 %r11, {{(tall ? StoredShared : $"{name}_as")}};
                {{(tall ? $"add.u32 %r12, %r11, {tileM / TensorTile * StageBytes};" : $"mov.u32 %r12, {name}_bs;")}}
                ld.param.u32 %r58, [p_lda];
                ld.param.u32 %r59, [p_ldb];
                ld.param.u32 %r60, [p_ldc];
                ld.param.u64 %rdaux, [p_aux];
            """);
        if (lowRank)
        {
            s.AppendLine("""
                    ld.param.u64 %lrd2, [p_u];
                    ld.param.u64 %lrd3, [p_v];
                """);
        }

        if (multi)
        {
            // This block's product: its column tile %r10 past the widths of the products before it.
            s.AppendLine(CultureInfo.InvariantCulture, $"""
                    setp.ge.u32 %pm0, %r10, %r2;
                    @!%pm0 bra PRODUCT_SET;
                    sub.u32 %r10, %r10, %r2;
                    ld.param.u64 %rd2, [p_b1];
                    ld.param.u64 %rd3, [p_c1];
                    ld.param.u64 %rdaux, [p_aux1];
                    ld.param.u32 %r2, [p_n1];
                    {(lowRank ? "ld.param.u64 %lrd2, [p_u1];" : "")}
                    {(lowRank ? "ld.param.u64 %lrd3, [p_v1];" : "")}
                    setp.ge.u32 %pm0, %r10, %r2;
                    @!%pm0 bra PRODUCT_POINTERS;
                    sub.u32 %r10, %r10, %r2;
                    ld.param.u64 %rd2, [p_b2];
                    ld.param.u64 %rd3, [p_c2];
                    ld.param.u64 %rdaux, [p_aux2];
                    ld.param.u32 %r2, [p_n2];
                    {(lowRank ? "ld.param.u64 %lrd2, [p_u2];" : "")}
                    {(lowRank ? "ld.param.u64 %lrd3, [p_v2];" : "")}
                PRODUCT_POINTERS:
                    cvta.to.global.u64 %rd2, %rd2;
                    cvta.to.global.u64 %rd3, %rd3;
                    add.u32 %r59, %r2, {cpw - 1};
                    shr.u32 %r59, %r59, {(int)Math.Log2(cpw)};
                    mov.u32 %r60, %r2;
                PRODUCT_SET:
                """);
        }
        if (mode == 0)
        {
            // Split k (gridDim.z > 1 on packed weights, or with p_sc = 0 on plain ones, whose z otherwise indexes a
            // batch): block z sums k [%r62, %r3) of chunks rounded to 32 (the int4 scale groups); the epilogue adds the
            // splits in split order.
            s.AppendLine($"""
                    mov.u32 %r49, %nctaid.z;
                    setp.gt.u32 %psplit, %r49, 1;
                    {(packed != 0 ? "" : "setp.eq.and.u64 %psplit, %rd6, 0, %psplit;")}
                    mov.u32 %r62, 0;
                    @!%psplit bra KSPLIT_DONE;
                    add.u32 %r61, %r3, %r49;
                    sub.u32 %r61, %r61, 1;
                    div.u32 %r61, %r61, %r49;
                    add.u32 %r61, %r61, 31;
                    and.b32 %r61, %r61, 0xFFFFFFE0;
                    mul.lo.u32 %r62, %r40, %r61;
                    add.u32 %r63, %r62, %r61;
                    min.u32 %r3, %r63, %r3;
                KSPLIT_DONE:
                """);
        }


        // Per-thread load coordinates (row within the tile, first of its two columns) and shared-memory store address.
        // A: %r13 row, %r14 column, %r15 store address; B: %r16, %r17, %r18. Leading dimensions (bytes): %rd9 / %rd10.
        void Coordinates(TileLoad t, string row, string column, string store, string smem, string leading, string ld)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"""
                    shr.u32 {row}, %r4, {(int)Math.Log2(t.PairsPerRow)};
                    and.b32 {column}, %r4, {t.PairsPerRow - 1};
                    shl.b32 {column}, {column}, 1;
                    mul.lo.u32 {store}, {row}, {t.Stride};
                    shl.b32 %r19, {column}, 1;
                    add.u32 {store}, {store}, %r19;
                    add.u32 {store}, {store}, {smem};
                    mul.wide.u32 {leading}, {ld}, 4;
                """);
        }

        Coordinates(a, "%r13", "%r14", "%r15", "%r11", "%rd9", "%r58");
        string storedRow = "", storedAt = "", storedTo = "", storedLane = "";
        string[] storedScales = [];
        if (code is not null)
        {
            // The thread's 16 decoded values: along k of stored row %r10 + (tid & 127) (its address once, before the loop), or
            // columns %r10 + 16 · warp of stored row k0 + lane (its address at every step).
            (storedAt, storedTo, storedLane) = (code.Int32(), code.Int32(), code.Int32());
            string place = code.Int32();
            s.AppendLine("""
                    cvta.to.global.u64 %k_weight, %k_weight;
                    cvta.to.global.u64 %k_scales, %k_scales;
                    cvta.to.global.u64 %k_zeros, %k_zeros;
                """);
            if (tb)
            {
                string last = code.Int32(), row = code.Int32();
                s.AppendLine(CultureInfo.InvariantCulture, $"""
                        and.b32 {storedLane}, %r4, {TensorTile - 1};
                        shr.u32 {place}, %r4, {(int)Math.Log2(TensorTile)};
                        shl.b32 {place}, {place}, 4;
                        mul.lo.u32 {storedTo}, {storedLane}, {NarrowStride};
                        shl.b32 {storedAt}, {place}, 1;
                        add.u32 {storedTo}, {storedTo}, {storedAt};
                        add.u32 {storedTo}, {storedTo}, %r12;
                        sub.u32 {last}, %r2, 1;
                        add.u32 {row}, %r10, {storedLane};
                        min.u32 {row}, {row}, {last};
                    """);
                storedRow = StoredRow(s, code, stored, row);
                storedLane = place;
            }
            else
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"""
                        mov.u32 {storedLane}, %r5;
                        shl.b32 {place}, %r6, 4;
                        mul.lo.u32 {storedTo}, {storedLane}, {WideStride};
                        shl.b32 {storedAt}, {place}, 1;
                        add.u32 {storedTo}, {storedTo}, {storedAt};
                        add.u32 {storedTo}, {storedTo}, %r12;
                        add.u32 {storedAt}, %r10, {place};
                    """);
            }
        }
        else if (packed == 0)
        {
            Coordinates(b, "%r16", "%r17", "%r18", "%r12", "%rd10", "%r59");
            if (storedB is 1 or 2)
            {
                s.AppendLine("""
                        ld.param.u64 %rd26, [p_aux];
                        cvta.to.global.u64 %rd26, %rd26;
                    """);
            }
        }
        else
        {
            // Packed B: %r16 = row in the tile, %r17 = word within the tile's row, %r18 = its shared-memory address.
            s.AppendLine(CultureInfo.InvariantCulture, $"""
                    shr.u32 %r16, %r4, {(int)Math.Log2(tileWords)};
                    and.b32 %r17, %r4, {tileWords - 1};
                    mul.lo.u32 %r18, %r16, {WideStride};
                    shl.b32 %r19, %r17, {(int)Math.Log2(cpw * 2)};
                    add.u32 %r18, %r18, %r19;
                    add.u32 %r18, %r18, %r12;
                    mul.wide.u32 %rd10, %r59, 4;
                    ld.param.u64 %rd26, [p_aux];
                    cvta.to.global.u64 %rd26, %rd26;
                """);
        }

        // ldmatrix lane addresses (without the stage offset), %r20 for A and %r21 for B; see the fragment layouts of
        // mma.m16n8k16 (row-major A 16 × 16, column-major B 16 × 8).
        if (!ta)
        {
            // A stored [m][k]: lanes 0-15 rows 0-15 at k 0, lanes 16-31 rows 0-15 at k 8 (non-transposed ldmatrix).
            s.AppendLine(CultureInfo.InvariantCulture, $"""
                    and.b32 %r22, %r5, 15;
                    shl.b32 %r23, %r7, {warpRowShift};
                    add.u32 %r22, %r22, %r23;
                    mul.lo.u32 %r20, %r22, {NarrowStride};
                    shr.u32 %r23, %r5, 4;
                    shl.b32 %r23, %r23, 4;
                    add.u32 %r20, %r20, %r23;
                    add.u32 %r20, %r20, %r11;
                """);
        }
        else
        {
            // A stored [k][m]: lane l reads k row (l & 7) + 8 (l >> 4) at m offset 8 ((l >> 3) & 1) (transposing ldmatrix).
            s.AppendLine(CultureInfo.InvariantCulture, $"""
                    and.b32 %r22, %r5, 7;
                    shr.u32 %r23, %r5, 4;
                    shl.b32 %r23, %r23, 3;
                    add.u32 %r22, %r22, %r23;
                    mul.lo.u32 %r20, %r22, {WideStride};
                    shr.u32 %r23, %r5, 3;
                    and.b32 %r23, %r23, 1;
                    shl.b32 %r23, %r23, 3;
                    shl.b32 %r24, %r7, 6;
                    add.u32 %r23, %r23, %r24;
                    shl.b32 %r23, %r23, 1;
                    add.u32 %r20, %r20, %r23;
                    add.u32 %r20, %r20, %r11;
                """);
        }

        if (tb)
        {
            // B stored [n][k]: lane l reads n row (l & 7) + 8 (l >> 4) at k offset 8 ((l >> 3) & 1) (non-transposed).
            s.AppendLine(CultureInfo.InvariantCulture, $"""
                    and.b32 %r22, %r5, 7;
                    shr.u32 %r23, %r5, 4;
                    shl.b32 %r23, %r23, 3;
                    add.u32 %r22, %r22, %r23;
                    shl.b32 %r24, %r8, 5;
                    add.u32 %r22, %r22, %r24;
                    mul.lo.u32 %r21, %r22, {NarrowStride};
                    shr.u32 %r23, %r5, 3;
                    and.b32 %r23, %r23, 1;
                    shl.b32 %r23, %r23, 4;
                    add.u32 %r21, %r21, %r23;
                    add.u32 %r21, %r21, %r12;
                """);
        }
        else
        {
            // B stored [k][n]: lane l reads k row (l & 15) at n offset 8 (l >> 4) (transposing ldmatrix).
            s.AppendLine(CultureInfo.InvariantCulture, $"""
                    and.b32 %r22, %r5, 15;
                    mul.lo.u32 %r21, %r22, {WideStride};
                    shr.u32 %r23, %r5, 4;
                    shl.b32 %r23, %r23, 3;
                    shl.b32 %r24, %r8, 5;
                    add.u32 %r23, %r23, %r24;
                    shl.b32 %r23, %r23, 1;
                    add.u32 %r21, %r21, %r23;
                    add.u32 %r21, %r21, %r12;
                """);
        }

        for (int i = 0; i < 64; i++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"    mov.f32 %c{i}, 0f00000000;");
        }

        if (half)
        {
            // The shifts of op(a)'s rows (%hrd0) and op(b)'s columns (%hrd1) of this batch entry (z indexes one only when p_sc
            // is set; with a split k it is the split), and the scales 2^shift of the lines this thread stages, read once:
            // A as stored, its 8 rows (%ha0-7); transposed, its 2 rows (%ha0-1); B as stored, its 2 columns (%hb0-1);
            // transposed, its 8 columns (%hb0-7). A line past the matrix scales by 1.
            s.AppendLine("""
                    ld.param.u64 %hrd0, [p_rowshift];
                    cvta.to.global.u64 %hrd0, %hrd0;
                    ld.param.u64 %hrd1, [p_colshift];
                    cvta.to.global.u64 %hrd1, %hrd1;
                    setp.ne.u64 %hp, %rd6, 0;
                    selp.u32 %hr1, %r40, 0, %hp;
                    mul.lo.u32 %hr2, %hr1, %r1;
                    mul.wide.u32 %hrd2, %hr2, 4;
                    add.u64 %hrd0, %hrd0, %hrd2;
                    mul.lo.u32 %hr2, %hr1, %r2;
                    mul.wide.u32 %hrd2, %hr2, 4;
                    add.u64 %hrd1, %hrd1, %hrd2;
                """);
            if (!ta)
            {
                for (int r = 0; r < a.Pairs; r++)
                {
                    s.AppendLine(CultureInfo.InvariantCulture, $"    add.u32 %hr3, %r9, %r13;\n    add.u32 %hr3, %hr3, {r * a.RowStep};");
                    s.AppendLine(ShiftScale($"%ha{r}", "%hr3", "%r1", "%hrd0"));
                }
            }
            else
            {
                for (int e = 0; e < 2; e++)
                {
                    s.AppendLine(CultureInfo.InvariantCulture, $"    add.u32 %hr3, %r9, %r14;\n    add.u32 %hr3, %hr3, {e};");
                    s.AppendLine(ShiftScale($"%ha{e}", "%hr3", "%r1", "%hrd0"));
                }
            }

            if (code is not null)
            {
                // The lines of a stored operand the thread decodes: its own row's one (x · W), or its 16 values' columns.
                storedScales = [.. Enumerable.Range(0, tb ? 1 : StoredTensorValues).Select(_ => code.Float32())];
                for (int i = 0; i < storedScales.Length; i++)
                {
                    s.AppendLine(tb ? $"    and.b32 %hr3, %r4, {TensorTile - 1};\n    add.u32 %hr3, %hr3, %r10;" : $"    add.u32 %hr3, {storedAt}, {i};");
                    s.AppendLine(ShiftScale(storedScales[i], "%hr3", "%r2", "%hrd1"));
                }
            }
            else if (!tb)
            {
                for (int e = 0; e < 2; e++)
                {
                    s.AppendLine(CultureInfo.InvariantCulture, $"    add.u32 %hr3, %r10, %r17;\n    add.u32 %hr3, %hr3, {e};");
                    s.AppendLine(ShiftScale($"%hb{e}", "%hr3", "%r2", "%hrd1"));
                }
            }
            else
            {
                for (int r = 0; r < b.Pairs; r++)
                {
                    s.AppendLine(CultureInfo.InvariantCulture, $"    add.u32 %hr3, %r10, %r16;\n    add.u32 %hr3, %hr3, {r * b.RowStep};");
                    s.AppendLine(ShiftScale($"%hb{r}", "%hr3", "%r2", "%hrd1"));
                }
            }
        }

        // Global → registers for the k tile starting at %r30: 8 pairs of adjacent floats per operand, zero outside the matrix.
        void Load(TileLoad t, string baseAddress, string leading, string row, string column, string staging)
        {
            if (storedB is 1 or 2 or 4 && t.Name == "b")
            {
                LoadPackedB(t, baseAddress, leading, row, column, staging);
                return;
            }

            bool words = storedB == 3 && t.Name == "b";                       // one bfloat16 pair per 32-bit word
            // outer / inner index of the thread's first pair.
            string outerBase = t.KIsOuter ? "%r30" : t.Tile, innerBase = t.KIsOuter ? t.Tile : "%r30";
            s.AppendLine(CultureInfo.InvariantCulture, $"""
                    add.u32 %r31, {outerBase}, {row};
                    add.u32 %r32, {innerBase}, {column};
                    setp.lt.u32 %p1, %r32, {t.InnerLimit};
                    add.u32 %r33, %r32, 1;
                    setp.lt.u32 %p2, %r33, {t.InnerLimit};
                    cvt.u64.u32 %rd11, %r31;
                    mul.lo.u64 %rd11, %rd11, {leading};
                    mul.wide.u32 %rd12, %r32, {(words ? 2 : 4)};
                    add.u64 %rd11, %rd11, %rd12;
                    add.u64 %rd11, %rd11, {baseAddress};
                    mul.lo.u64 %rd13, {leading}, {t.RowStep};
                """);
            for (int r = 0; r < t.Pairs; r++)
            {
                if (words)
                {
                    // The pair (k, k + 1) is one word; a row's odd last value is paired with the weight's zero padding.
                    s.AppendLine(CultureInfo.InvariantCulture, $"""
                            setp.lt.u32 %p3, %r31, {t.OuterLimit};
                            and.pred %p4, %p3, %p1;
                            mov.b32 %gw{r}, 0;
                            @%p4 ld.global.b32 %gw{r}, [%rd11];
                            add.u32 %r31, %r31, {t.RowStep};
                            add.u64 %rd11, %rd11, %rd13;
                        """);
                    continue;
                }

                s.AppendLine(CultureInfo.InvariantCulture, $"""
                        setp.lt.u32 %p3, %r31, {t.OuterLimit};
                        and.pred %p4, %p3, %p1;
                        and.pred %p5, %p3, %p2;
                        mov.f32 {staging}{2 * r}, 0f00000000;
                        mov.f32 {staging}{2 * r + 1}, 0f00000000;
                        @%p4 ld.global.f32 {staging}{2 * r}, [%rd11];
                        @%p5 ld.global.f32 {staging}{2 * r + 1}, [%rd11+4];
                        add.u32 %r31, %r31, {t.RowStep};
                        add.u64 %rd11, %rd11, %rd13;
                    """);
            }
        }

        // The same pairs of a packed B as stored: two neighbouring values of a word, widened (times their scales).
        void LoadPackedB(TileLoad t, string baseAddress, string leading, string row, string column, string staging)
        {
            int values = storedB switch { 1 => 4, 2 => 8, _ => 2 }, bits = 32 / values;
            s.AppendLine(CultureInfo.InvariantCulture, $"""
                    add.u32 %r31, {t.Tile}, {row};
                    add.u32 %r32, %r30, {column};
                    setp.lt.u32 %p1, %r32, {t.InnerLimit};
                    add.u32 %r33, %r32, 1;
                    setp.lt.u32 %p2, %r33, {t.InnerLimit};
                    cvt.u64.u32 %rd11, %r31;
                    mul.lo.u64 %rd11, %rd11, {leading};
                    shr.u32 %r33, %r32, {(int)Math.Log2(values)};
                    mul.wide.u32 %rd12, %r33, 4;
                    add.u64 %rd11, %rd11, %rd12;
                    add.u64 %rd11, %rd11, {baseAddress};
                    mul.lo.u64 %rd13, {leading}, {t.RowStep};
                    and.b32 %r36, %r32, {values - 1};
                    mul.lo.u32 %r36, %r36, {bits};
                    add.u32 %r37, %r36, {bits};
                """);
            if (storedB == 1)
            {
                s.AppendLine("""
                        mul.wide.u32 %rd12, %r32, 4;
                        add.u64 %rd12, %rd12, %rd26;
                        mov.f32 %gs0, 0f00000000;
                        mov.f32 %gs1, 0f00000000;
                        @%p1 ld.global.f32 %gs0, [%rd12];
                        @%p2 ld.global.f32 %gs1, [%rd12+4];
                    """);
            }

            // Rows of W that share a scale group: the tile starts at a multiple of it, so do a thread's rows.
            const int Group = 32;
            int perGroup = Math.Max(1, Group / t.RowStep);
            if (storedB == 2)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"""
                        shr.u32 %r33, %r31, {(int)Math.Log2(Group)};
                        shl.b32 %r38, %r59, 3;
                        mul.lo.u32 %r33, %r33, %r38;
                        add.u32 %r33, %r33, %r32;
                        mul.wide.u32 %rd12, %r33, 4;
                        add.u64 %rd12, %rd12, %rd26;
                        mul.wide.u32 %rd25, %r38, {4 * Math.Max(1, t.RowStep / Group)};
                    """);
            }

            for (int r = 0; r < t.Pairs; r++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"""
                        setp.lt.u32 %p3, %r31, {t.OuterLimit};
                        and.pred %p4, %p3, %p1;
                        and.pred %p5, %p3, %p2;
                        mov.b32 %gw{r}, 0;
                        @%p4 ld.global.b32 %gw{r}, [%rd11];
                    """);
                if (storedB == 2 && r % perGroup == 0)
                {
                    s.AppendLine(CultureInfo.InvariantCulture, $"""
                            mov.f32 %gs{r / perGroup * 2}, 0f00000000;
                            mov.f32 %gs{r / perGroup * 2 + 1}, 0f00000000;
                            @%p4 ld.global.f32 %gs{r / perGroup * 2}, [%rd12];
                            @%p5 ld.global.f32 %gs{r / perGroup * 2 + 1}, [%rd12+4];
                            add.u64 %rd12, %rd12, %rd25;
                        """);
                }

                s.AppendLine(CultureInfo.InvariantCulture, $"""
                        add.u32 %r31, %r31, {t.RowStep};
                        add.u64 %rd11, %rd11, %rd13;
                    """);
            }

            for (int r = 0; r < t.Pairs; r++)
            {
                if (storedB == 4)
                {
                    WidenHalves($"%gw{r}", $"{staging}{2 * r}", $"{staging}{2 * r + 1}");
                    continue;
                }

                int scale = storedB == 1 ? 0 : r / perGroup * 2;
                for (int j = 0; j < 2; j++)
                {
                    s.AppendLine(CultureInfo.InvariantCulture, $"""
                            bfe.s32 %r38, %gw{r}, {(j == 0 ? "%r36" : "%r37")}, {bits};
                            cvt.rn.f32.s32 {staging}{2 * r + j}, %r38;
                            mul.f32 {staging}{2 * r + j}, {staging}{2 * r + j}, %gs{scale + j};
                        """);
                }
            }
        }

        // The two IEEE halves of a word as float32, the low one first.
        void WidenHalves(string word, string low, string high) => s.AppendLine(CultureInfo.InvariantCulture, $"""
                shr.u32 %r38, {word}, 16;
                cvt.u16.u32 %gh0, {word};
                cvt.u16.u32 %gh1, %r38;
                cvt.f32.f16 {low}, %gh0;
                cvt.f32.f16 {high}, %gh1;
            """);

        // Registers → shared memory stage %r34 (byte offset 0 or StageBytes), rounded to bfloat16 pairs.
        void Store(TileLoad t, string store, string staging)
        {
            s.AppendLine($"    add.u32 %r35, {store}, %r34;");
            for (int r = 0; r < t.Pairs; r++)
            {
                if (storedB == 3 && t.Name == "b")
                {
                    s.AppendLine(CultureInfo.InvariantCulture, $"    st.shared.b32 [%r35+{r * t.RowStep * t.Stride}], %gw{r};");
                    continue;
                }

                if (half)
                {
                    // The pair's scales: one row's (A as stored, B transposed: both values on one line) or two lines'.
                    bool oneLine = t.Name == "a" ? !ta : tb;
                    string prefix = t.Name == "a" ? "%ha" : "%hb";
                    string low = oneLine ? $"{prefix}{r}" : $"{prefix}0", high = oneLine ? $"{prefix}{r}" : $"{prefix}1";
                    s.AppendLine(CultureInfo.InvariantCulture, $"""
                            mul.f32 {staging}{2 * r}, {staging}{2 * r}, {low};
                            mul.f32 {staging}{2 * r + 1}, {staging}{2 * r + 1}, {high};
                            cvt.rn.f16x2.f32 %r36, {staging}{2 * r + 1}, {staging}{2 * r};
                            st.shared.b32 [%r35+{r * t.RowStep * t.Stride}], %r36;
                        """);
                    continue;
                }

                s.AppendLine(CultureInfo.InvariantCulture, $"""
                        cvt.rn.bf16x2.f32 %r36, {staging}{2 * r + 1}, {staging}{2 * r};
                        st.shared.b32 [%r35+{r * t.RowStep * t.Stride}], %r36;
                    """);
            }
        }

        // Packed B: the words of rows k0 + row (+ wordRows · i), word bn / cpw + %r17; zero past the matrix.
        void LoadPacked()
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"""
                    add.u32 %r31, %r30, %r16;
                    shr.u32 %r32, %r10, {(int)Math.Log2(cpw)};
                    add.u32 %r32, %r32, %r17;
                    setp.lt.u32 %p1, %r32, %r59;
                    cvt.u64.u32 %rd11, %r31;
                    mul.lo.u64 %rd11, %rd11, %rd10;
                    mul.wide.u32 %rd12, %r32, 4;
                    add.u64 %rd11, %rd11, %rd12;
                    add.u64 %rd11, %rd11, %rd2;
                    mul.lo.u64 %rd13, %rd10, {wordRows};
                """);
            for (int i = 0; i < wordsPerThread; i++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"""
                        setp.lt.u32 %p3, %r31, %r3;
                        and.pred %p4, %p3, %p1;
                        mov.b32 %gw{i}, 0;
                        @%p4 ld.global.b32 %gw{i}, [%rd11];
                        add.u32 %r31, %r31, {wordRows};
                        add.u64 %rd11, %rd11, %rd13;
                    """);
            }

            if (packed == 2)
            {
                // The tile's rows share one scale group (k0 is a multiple of 32): 8 scales per word, one word per 16 rows.
                s.AppendLine($$"""
                        shr.u32 %r33, %r30, 5;
                        shl.b32 %r36, %r59, 3;
                        mul.lo.u32 %r33, %r33, %r36;
                        shl.b32 %r36, %r32, 3;
                        add.u32 %r33, %r33, %r36;
                        mul.wide.u32 %rd12, %r33, 4;
                        add.u64 %rd12, %rd12, %rd26;
                        setp.lt.u32 %p3, %r30, %r3;
                        and.pred %p4, %p3, %p1;
                        mov.f32 %gs0, 0f00000000;
                        mov.f32 %gs1, 0f00000000;
                        mov.f32 %gs2, 0f00000000;
                        mov.f32 %gs3, 0f00000000;
                        mov.f32 %gs4, 0f00000000;
                        mov.f32 %gs5, 0f00000000;
                        mov.f32 %gs6, 0f00000000;
                        mov.f32 %gs7, 0f00000000;
                        @%p4 ld.global.v4.f32 {%gs0, %gs1, %gs2, %gs3}, [%rd12];
                        @%p4 ld.global.v4.f32 {%gs4, %gs5, %gs6, %gs7}, [%rd12+16];
                    """);
            }
        }

        void StorePacked()
        {
            s.AppendLine("    add.u32 %r35, %r18, %r34;");
            for (int i = 0; i < wordsPerThread; i++)
            {
                int offset = i * wordRows * WideStride;
                if (packed == 3)
                {
                    s.AppendLine(CultureInfo.InvariantCulture, $"    st.shared.b32 [%r35+{offset}], %gw{i};");
                    continue;
                }

                if (packed == 4)
                {
                    WidenHalves($"%gw{i}", "%gx0", "%gx1");
                    s.AppendLine(CultureInfo.InvariantCulture, $"""
                            cvt.rn.bf16x2.f32 %r36, %gx1, %gx0;
                            st.shared.b32 [%r35+{offset}], %r36;
                        """);
                    continue;
                }

                int values = packed == 1 ? 4 : 8, bits = packed == 1 ? 8 : 4;
                for (int j = 0; j < values; j++)
                {
                    s.AppendLine(CultureInfo.InvariantCulture, $"""
                            bfe.s32 %r36, %gw{i}, {j * bits}, {bits};
                            cvt.rn.f32.s32 %gx{j}, %r36;
                        """);
                    if (packed == 2)
                    {
                        s.AppendLine(CultureInfo.InvariantCulture, $"    mul.f32 %gx{j}, %gx{j}, %gs{j};");
                    }
                }

                s.AppendLine("""
                        cvt.rn.bf16x2.f32 %r36, %gx1, %gx0;
                        cvt.rn.bf16x2.f32 %r37, %gx3, %gx2;
                    """);
                if (packed == 1)
                {
                    s.AppendLine(CultureInfo.InvariantCulture, $$"""    st.shared.v2.b32 [%r35+{{offset}}], {%r36, %r37};""");
                }
                else
                {
                    s.AppendLine(CultureInfo.InvariantCulture, $$"""
                            cvt.rn.bf16x2.f32 %r38, %gx5, %gx4;
                            cvt.rn.bf16x2.f32 %r57, %gx7, %gx6;
                            st.shared.v4.b32 [%r35+{{offset}}], {%r36, %r37, %r38, %r57};
                        """);
                }
            }
        }

        string[] decoded = [];

        // The tile at %r30 of a stored operand, decoded: rows past the matrix give outputs no one stores, or (B as stored) zeros.
        void LoadStored()
        {
            if (tb)
            {
                s.AppendLine($"    add.u32 {storedAt}, %r30, {storedLane};");
                decoded = code!.Unit(s, StoredTensorValues, storedRow, storedAt, "%k_k", stored.Whole);
                return;
            }

            string row = code!.Int32(), inside = code.Truth(), last = code.Int32();
            s.AppendLine($"""
                    add.u32 {row}, %r30, {storedLane};
                    setp.lt.u32 {inside}, {row}, %r3;
                    sub.u32 {last}, %r3, 1;
                    min.u32 {row}, {row}, {last};
                """);
            decoded = code.Unit(s, StoredTensorValues, StoredRow(s, code, stored, row), storedAt, "%r2", stored.Whole);
            foreach (string value in decoded)
            {
                s.AppendLine($"    selp.f32 {value}, {value}, 0f00000000, {inside};");
            }
        }

        void StoreStored()
        {
            var pairs = new string[StoredTensorValues / 2];
            for (int i = 0; i < pairs.Length; i++)
            {
                pairs[i] = code!.Int32();
                if (half)
                {
                    foreach (int at in new[] { 2 * i, 2 * i + 1 })
                    {
                        s.AppendLine($"    mul.f32 {decoded[at]}, {decoded[at]}, {storedScales[tb ? 0 : at]};");
                    }
                }

                s.AppendLine($"    cvt.rn.{(half ? "f16x2" : "bf16x2")}.f32 {pairs[i]}, {decoded[2 * i + 1]}, {decoded[2 * i]};");
            }

            s.AppendLine($"    add.u32 %r35, {storedTo}, %r34;");
            for (int i = 0; i < pairs.Length; i += 4)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"    st.shared.v4.b32 [%r35+{4 * i}], {{{string.Join(", ", pairs.AsSpan(i, 4).ToArray())}}};");
            }
        }

        void LoadB()
        {
            if (packed == 0)
            {
                Load(b, "%rd2", "%rd10", "%r16", "%r17", "%gb");
            }
            else
            {
                LoadPacked();
            }
        }

        void StoreB()
        {
            if (packed == 0)
            {
                Store(b, "%r18", "%gb");
            }
            else
            {
                StorePacked();
            }
        }

        if (code is not null)
        {
            StoredSteps();
        }
        else
        {
            Steps();
        }

        // The k steps over stored rows: as Steps (the next tile is read while this one is multiplied), but with one copy of the
        // decoding, the longest part of these kernels: the first pass has nothing to multiply yet.
        void StoredSteps()
        {
            string started = code!.Truth(), decodes = code.Truth();
            s.AppendLine(CultureInfo.InvariantCulture, $"""
                    sub.u32 %r30, %r62, {TensorK};
                    mov.u32 %r34, {stageBytes};
                    setp.lt.u32 {decodes}, %r4, {TensorTile * TensorK / StoredTensorValues};
                    setp.ne.u32 {started}, %r4, %r4;
                """);
            // The input's panel: the tile's rows of a step's 32 values one after another, copied 16 bytes a load, a row's 64 bytes
            // by four threads. What lies past the rows there are is zero (past the inner size the panels hold zeros themselves).
            const int PanelBytes = 2 * TensorK, Copy = 16, Copies = PanelBytes / Copy;
            int copies = tileM * Copies / threads;
            string panels = code.Int64(), panelStep = code.Int64(), panel = code.Int64(), panelTo = code.Int32(), panelRow = code.Int32();
            string[] panelWithin = [.. Enumerable.Range(0, copies).Select(_ => code.Truth())];
            string[][] panelWords = [.. Enumerable.Range(0, copies).Select(_ => Enumerable.Range(0, 4).Select(_ => code.Int32()).ToArray())];
            if (stored.Panels)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"""
                        mul.wide.u32 {panels}, %r9, {PanelBytes};
                        add.u64 {panels}, {panels}, %rd1;
                        mul.wide.u32 {panel}, %r4, {Copy};
                        add.u64 {panels}, {panels}, {panel};
                        shl.b64 {panelStep}, %rd9, {(int)Math.Log2(PanelBytes / 4)};
                        shr.u32 {panelRow}, %r4, {(int)Math.Log2(Copies)};
                        and.b32 {panelTo}, %r4, {Copies - 1};
                        shl.b32 {panelTo}, {panelTo}, {(int)Math.Log2(Copy)};
                        mad.lo.u32 {panelTo}, {panelRow}, {a.Stride}, {panelTo};
                        add.u32 {panelTo}, {panelTo}, %r11;
                        add.u32 {panelRow}, {panelRow}, %r9;
                    """);
                foreach (string within in panelWithin)
                {
                    s.AppendLine($"    setp.lt.u32 {within}, {panelRow}, %r1;\n    add.u32 {panelRow}, {panelRow}, {threads / Copies};");
                }
            }

            s.AppendLine(CultureInfo.InvariantCulture, $"""
                KLOOP:
                    add.u32 %r30, %r30, {TensorK};
                    setp.lt.u32 %p11, %r30, %r3;
                    @!%p11 bra.uni NOLOAD;
                """);
            if (stored.Panels)
            {
                LoadPanel();
            }
            else
            {
                Load(a, "%rd1", "%rd9", "%r13", "%r14", "%ga");
            }

            Decoders("READ_PAST", LoadStored);
            s.AppendLine($"""
                NOLOAD:
                    @!{started} bra.uni NOPRODUCT;
                    add.u32 %r39, %r20, %r34;
                    add.u32 %r41, %r21, %r34;
                """);
            Mma();
            s.AppendLine(CultureInfo.InvariantCulture, $"""
                NOPRODUCT:
                    @!%p11 bra.uni KEND;
                    xor.b32 %r34, %r34, {stageBytes};
                """);
            if (stored.Panels)
            {
                StorePanel();
            }
            else
            {
                Store(a, "%r15", "%ga");
            }

            Decoders("STORE_PAST", StoreStored);
            s.AppendLine($"""
                    setp.eq.u32 {started}, %r4, %r4;
                    bar.sync 0;
                    bra.uni KLOOP;
                KEND:
                """);

            void LoadPanel()
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"    shr.u32 {panelRow}, %r30, {(int)Math.Log2(TensorK)};\n    cvt.u64.u32 {panel}, {panelRow};\n    mad.lo.u64 {panel}, {panel}, {panelStep}, {panels};");
                for (int i = 0; i < copies; i++)
                {
                    foreach (string word in panelWords[i])
                    {
                        s.AppendLine($"    mov.b32 {word}, 0;");
                    }

                    s.AppendLine(CultureInfo.InvariantCulture, $"    @{panelWithin[i]} ld.global.v4.b32 {{{string.Join(", ", panelWords[i])}}}, [{panel}+{i * threads * Copy}];");
                }
            }

            void StorePanel()
            {
                s.AppendLine($"    add.u32 %r35, {panelTo}, %r34;");
                for (int i = 0; i < copies; i++)
                {
                    s.AppendLine(CultureInfo.InvariantCulture, $"    st.shared.v4.b32 [%r35+{i * (threads / Copies) * a.Stride}], {{{string.Join(", ", panelWords[i])}}};");
                }
            }

            // A tall tile's weights are the warps' of a 128-row one: the threads past those go on to the product. Every one of them
            // decoding half as many values would read each block's scales twice as often, and the reads are what these steps cost.
            void Decoders(string past, Action work)
            {
                if (tall)
                {
                    s.AppendLine($"    @!{decodes} bra.uni {past};");
                }

                work();
                if (tall)
                {
                    s.AppendLine($"{past}:");
                }
            }
        }

        void Steps()
        {
            s.AppendLine($"""
                    mov.u32 %r30, {(mode == 0 ? "%r62" : "0")};
                    mov.u32 %r34, 0;
                """);
            Load(a, "%rd1", "%rd9", "%r13", "%r14", "%ga");
            LoadB();
            Store(a, "%r15", "%ga");
            StoreB();
            s.AppendLine("""
                    bar.sync 0;
                KLOOP:
                    setp.ge.u32 %p10, %r30, %r3;
                    @%p10 bra KEND;
                    add.u32 %r37, %r30, 32;
                    setp.lt.u32 %p11, %r37, %r3;
                    mov.u32 %r30, %r37;
                    @!%p11 bra NOLOAD;
                """);
            Load(a, "%rd1", "%rd9", "%r13", "%r14", "%ga");
            LoadB();
            s.AppendLine("""
                NOLOAD:
                    add.u32 %r39, %r20, %r34;
                    add.u32 %r41, %r21, %r34;
                """);

            Mma();

            s.AppendLine(CultureInfo.InvariantCulture, $"""
                    @!%p11 bra NOSTORE;
                    xor.b32 %r34, %r34, {StageBytes};
                """);
            Store(a, "%r15", "%ga");
            StoreB();
            s.AppendLine("""
                NOSTORE:
                    bar.sync 0;
                    bra KLOOP;
                KEND:
                """);
        }

        // Two k16 steps over the current stage (%r39 / %r41: its A / B lane addresses).
        void Mma()
        {
            for (int kk = 0; kk < 2; kk++)
            {
                for (int mt = 0; mt < mts; mt++)
                {
                    int offset = ta ? kk * 16 * WideStride + mt * 16 * 2 : mt * 16 * NarrowStride + kk * 32;
                    s.AppendLine(CultureInfo.InvariantCulture, $"    ldmatrix.sync.aligned.m8n8.x4{(ta ? ".trans" : "")}.shared.b16 {{%fa{4 * mt}, %fa{4 * mt + 1}, %fa{4 * mt + 2}, %fa{4 * mt + 3}}}, [%r39+{offset}];");
                }

                for (int np = 0; np < 2; np++)
                {
                    int offset = tb ? np * 16 * NarrowStride + kk * 32 : kk * 16 * WideStride + np * 16 * 2;
                    s.AppendLine(CultureInfo.InvariantCulture, $"    ldmatrix.sync.aligned.m8n8.x4{(tb ? "" : ".trans")}.shared.b16 {{%fb{4 * np}, %fb{4 * np + 1}, %fb{4 * np + 2}, %fb{4 * np + 3}}}, [%r41+{offset}];");
                }

                for (int mt = 0; mt < mts; mt++)
                {
                    for (int nt = 0; nt < 4; nt++)
                    {
                        int c = (mt * 4 + nt) * 4, fb = (nt / 2) * 4 + (nt % 2) * 2;
                        s.AppendLine(string.Create(CultureInfo.InvariantCulture, $"    mma.sync.aligned.m16n8k16.row.col.f32.{(half ? "f16.f16" : "bf16.bf16")}.f32 {{%c{c}, %c{c + 1}, %c{c + 2}, %c{c + 3}}}, ")
                                     + string.Create(CultureInfo.InvariantCulture, $"{{%fa{4 * mt}, %fa{4 * mt + 1}, %fa{4 * mt + 2}, %fa{4 * mt + 3}}}, {{%fb{fb}, %fb{fb + 1}}}, ")
                                     + string.Create(CultureInfo.InvariantCulture, $"{{%c{c}, %c{c + 1}, %c{c + 2}, %c{c + 3}}};"));
                    }
                }
            }
        }

        if (lowRank)
        {
            // One more k step: u's tile as A (rows of r), v's as B (r × n as stored, or n × r transposed), zero past r.
            var u = a with { Name = "u", InnerLimit = "%lr7" };
            var v = tb ? new TileLoad("v", KIsOuter: false, Width: TensorK, OuterLimit: "%r2", InnerLimit: "%lr7", Tile: "%r10")
                       : new TileLoad("v", KIsOuter: true, Width: TensorTile, OuterLimit: "%lr7", InnerLimit: "%r2", Tile: "%r10");
            s.AppendLine("""
                    setp.eq.u64 %plr, %lrd2, 0;
                    mov.u32 %lr0, %ctaid.z;
                    mov.u32 %lr4, %nctaid.z;
                    setp.gt.u32 %p10, %lr4, 1;
                    setp.ne.and.u32 %p10, %lr0, 0, %p10;
                    or.pred %plr, %plr, %p10;
                    @%plr bra LR_DONE;
                    cvta.to.global.u64 %lrd2, %lrd2;
                    cvta.to.global.u64 %lrd3, %lrd3;
                    ld.param.u32 %lr7, [p_r];
                    mul.wide.u32 %lrd1, %lr7, 4;
                    mov.u32 %r30, 0;
                    mov.u32 %r34, 0;
                """);
            Coordinates(v, "%lr1", "%lr2", "%lr3", "%r12", "%lrd4", tb ? "%lr7" : "%r2");
            Load(u, "%lrd2", "%lrd1", "%r13", "%r14", "%ga");
            Load(v, "%lrd3", "%lrd4", "%lr1", "%lr2", "%gb");
            Store(u, "%r15", "%ga");
            Store(v, "%lr3", "%gb");
            s.AppendLine("""
                    bar.sync 0;
                    mov.u32 %r39, %r20;
                    mov.u32 %r41, %r21;
                """);
            Mma();
            s.AppendLine("LR_DONE:");
        }

        EmitTensorEpilogue(s, mode, half ? t => UndoShifts(t, mts) : packed == 1 ? t => ColumnScales(t, mts) : null, splitK: mode == 0, mts: mts,
            residual: residual, threads: threads);
        s.AppendLine("""
                ret;
            }
            """);
        if (multi)
        {
            // Every read of the scales (and the epilogue's auxiliary pointer) takes the selected product's.
            foreach (string register in new[] { "%rd21", "%rd24", "%rd25", "%rd26" })
            {
                s.Replace($"ld.param.u64 {register}, [p_aux];", $"mov.u64 {register}, %rdaux;");
            }
        }

        if (code is not null)
        {
            s.Replace(StoredDeclarations, code.Declarations + """

                    .reg .u64 %k_weight, %k_rowbytes, %k_scales, %k_zeros;
                    .reg .u32 %k_blockrows, %k_scalecolumns, %k_k;
                    ld.param.u64 %k_weight, [p_b];
                    ld.param.u64 %k_rowbytes, [p_rowbytes];
                    ld.param.u64 %k_scales, [p_scales];
                    ld.param.u64 %k_zeros, [p_zeros];
                    ld.param.u32 %k_blockrows, [p_blockrows];
                    ld.param.u32 %k_scalecolumns, [p_scalecolumns];
                    ld.param.u32 %k_k, [p_k];
                """);
        }

        sb.Append(s);
        sb.AppendLine();
    }

    // Values a thread decodes of a stored operand's tile at a time, and where its registers' declarations go once they are counted.
    private const int StoredTensorValues = 16;

    // The shared memory a stored kernel takes at launch, declared by its module.
    private const string StoredShared = "stored_smem";

    private const string StoredDeclarations = "//stored-declarations";

    // The epilogue of the tensor-core products (and of the 8-bit ones): c[row, col] = beta·c + f(acc), rows (lane >> 2)
    // and +8 of each m16 tile, columns 2 (lane & 3) and +1 of each n8 tile. %r42 = first row, %r43 = first column,
    // %rd14 = its address, %rd15 = a row in bytes. Expects %r1 = m, %r2 = n, %r5 = lane, %r7 / %r8 = the warp's tile row /
    // column, %r9 / %r10 = the block's first row / column, %r60 = ldc, %rd3 = c, %beta / %pbeta, float accumulators %c0-63,
    // and the parameters p_bias and p_aux. `scale` may rescale the accumulators once %r42 / %r43 are set. With `splitK`
    // (mode 0), %psplit (set by the caller) marks a split k: each block writes its partial sums to its slot of p_ws, and
    // the last block of each output tile to finish (counted in p_cnt, which it leaves zero) adds the slots in split order
    // 0, 1, 2, … and runs the epilogue once, as one block without a split would: the scales, beta·c, the bias and the
    // residual applied once to the ordered sum, so a result never depends on which block finished first (rule 86).
    // mts: the m16 slices of each warp (4: 64 rows, the 128-row tiles and the tall ones, of `threads` threads; 2: 32 rows, the 64-row tiles).
    // residual (mode 0): aux (c's layout) added after the bias.
    private static void EmitTensorEpilogue(StringBuilder s, int mode, Action<StringBuilder>? scale, bool splitK = false, int mts = 4, bool residual = false, int threads = TensorThreads)
    {
        if (splitK)
        {
            SplitSum(s, mts, threads);
        }

        // Epilogue: c[row, col] = acc + beta · c (rows (lane >> 2) and +8 of each m16 tile, columns 2 (lane & 3) and +1
        // of each n8 tile). %r42 = first row, %r43 = first column, %rd14 = its address, %rd15 = a row in bytes.
        s.AppendLine(CultureInfo.InvariantCulture, $"""
                shr.u32 %r42, %r5, 2;
                shl.b32 %r44, %r7, {(int)Math.Log2(mts * 16)};
                add.u32 %r42, %r42, %r44;
                add.u32 %r42, %r42, %r9;
                and.b32 %r43, %r5, 3;
                shl.b32 %r43, %r43, 1;
                shl.b32 %r44, %r8, 5;
                add.u32 %r43, %r43, %r44;
                add.u32 %r43, %r43, %r10;
                mul.wide.u32 %rd15, %r60, 4;
                cvt.u64.u32 %rd14, %r42;
                mul.lo.u64 %rd14, %rd14, %rd15;
                mul.wide.u32 %rd16, %r43, 4;
                add.u64 %rd14, %rd14, %rd16;
                add.u64 %rd14, %rd14, %rd3;
            """);
        // Per row group (8 elements of one row): read the old values first, all at once (pairs as 8-byte loads when n is
        // even, so both columns share an aligned pair), then add and store. Reading them one by one between the stores
        // made the epilogue wait on memory 64 times per thread, halving the speed of beta ≠ 0 products.
        // Bias (optional, one value per column): this thread's 8 columns, loaded once.
        // Pairs are 8-byte aligned when ldc is even and c (and the auxiliary tensor, same layout) start 8-byte aligned.
        // Modes: 0 plain; 1 GELU: aux (if any) = acc + bias, c = beta·c + gelu(acc + bias); 2 GELU gradient:
        // c = beta·c + acc · gelu'(aux) (no bias).
        s.AppendLine("""
                ld.param.u64 %rd21, [p_aux];
                setp.ne.u64 %paux, %rd21, 0;
                cvta.to.global.u64 %rd21, %rd21;
                and.b32 %r47, %r60, 1;
                setp.eq.u32 %peven, %r47, 0;
                cvt.u32.u64 %r47, %rd3;
                ld.param.u64 %rd24, [p_aux];
                cvt.u32.u64 %r48, %rd24;
                or.b32 %r47, %r47, %r48;
                and.b32 %r47, %r47, 7;
                setp.eq.and.u32 %peven, %r47, 0, %peven;
                sub.u64 %rd22, %rd21, %rd3;
                ld.param.u64 %rd18, [p_bias];
                setp.ne.u64 %pbias, %rd18, 0;
                cvta.to.global.u64 %rd18, %rd18;
            """);
        for (int nt = 0; nt < 4; nt++)
        {
            for (int j = 0; j < 2; j++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $$"""
                        mov.f32 %bias{{2 * nt + j}}, 0f00000000;
                        add.u32 %r46, %r43, {{nt * 8 + j}};
                        setp.lt.u32 %p9, %r46, %r2;
                        and.pred %p9, %p9, %pbias;
                        mul.wide.u32 %rd20, %r46, 4;
                        add.u64 %rd19, %rd18, %rd20;
                        @%p9 ld.global.f32 %bias{{2 * nt + j}}, [%rd19];
                    """);
            }
        }

        scale?.Invoke(s);
        for (int mt = 0; mt < mts; mt++)
        {
            for (int half = 0; half < 2; half++)
            {
                int dr = mt * 16 + half * 8;
                s.AppendLine(CultureInfo.InvariantCulture, $"""
                        add.u32 %r45, %r42, {dr};
                        setp.lt.u32 %p6, %r45, %r1;
                        mul.lo.u64 %rd17, %rd15, {dr};
                        add.u64 %rd17, %rd17, %rd14;
                    """);
                for (int nt = 0; nt < 4; nt++)
                {
                    // %q(3nt): the pair as one vector; %q(3nt+1), %q(3nt+2): single columns (odd n, or the last column).
                    s.AppendLine(CultureInfo.InvariantCulture, $"""
                            add.u32 %r46, %r43, {nt * 8};
                            setp.lt.u32 %q{3 * nt + 1}, %r46, %r2;
                            and.pred %q{3 * nt + 1}, %q{3 * nt + 1}, %p6;
                            add.u32 %r46, %r46, 1;
                            setp.lt.u32 %q{3 * nt + 2}, %r46, %r2;
                            and.pred %q{3 * nt + 2}, %q{3 * nt + 2}, %p6;
                            and.pred %q{3 * nt}, %q{3 * nt + 2}, %peven;
                            not.pred %qnot, %q{3 * nt};
                            and.pred %q{3 * nt + 1}, %q{3 * nt + 1}, %qnot;
                            and.pred %q{3 * nt + 2}, %q{3 * nt + 2}, %qnot;
                            mov.f32 %e{2 * nt}, 0f00000000;
                            mov.f32 %e{2 * nt + 1}, 0f00000000;
                        """);
                }

                int group = mt * 2 + half;
                s.AppendLine(CultureInfo.InvariantCulture, $"@!%pbeta bra EPI_AUX_{group};");
                for (int nt = 0; nt < 4; nt++)
                {
                    s.AppendLine(CultureInfo.InvariantCulture, $$"""
                            @%q{{3 * nt}} ld.global.v2.f32 {%e{{2 * nt}}, %e{{2 * nt + 1}}}, [%rd17+{{nt * 32}}];
                            @%q{{3 * nt + 1}} ld.global.f32 %e{{2 * nt}}, [%rd17+{{nt * 32}}];
                            @%q{{3 * nt + 2}} ld.global.f32 %e{{2 * nt + 1}}, [%rd17+{{nt * 32 + 4}}];
                        """);
                }

                s.AppendLine(CultureInfo.InvariantCulture, $"EPI_AUX_{group}:");
                s.AppendLine("add.u64 %rd23, %rd17, %rd22;");
                if (mode == 2)
                {
                    // The pre-activations (same layout as c, at c + %rd22).
                    for (int nt = 0; nt < 4; nt++)
                    {
                        s.AppendLine(CultureInfo.InvariantCulture, $$"""
                                @%q{{3 * nt}} ld.global.v2.f32 {%h{{2 * nt}}, %h{{2 * nt + 1}}}, [%rd23+{{nt * 32}}];
                                @%q{{3 * nt + 1}} ld.global.f32 %h{{2 * nt}}, [%rd23+{{nt * 32}}];
                                @%q{{3 * nt + 2}} ld.global.f32 %h{{2 * nt + 1}}, [%rd23+{{nt * 32 + 4}}];
                            """);
                    }
                }

                // Mode 0.
                for (int nt = 0; nt < 4 && mode == 0; nt++)
                {
                    int c = (mt * 4 + nt) * 4 + half * 2;
                    s.AppendLine(CultureInfo.InvariantCulture, $$"""
                            fma.rn.f32 %e{{2 * nt}}, %e{{2 * nt}}, %beta, %c{{c}};
                            fma.rn.f32 %e{{2 * nt + 1}}, %e{{2 * nt + 1}}, %beta, %c{{c + 1}};
                            add.f32 %e{{2 * nt}}, %e{{2 * nt}}, %bias{{2 * nt}};
                            add.f32 %e{{2 * nt + 1}}, %e{{2 * nt + 1}}, %bias{{2 * nt + 1}};
                        """);
                }

                if (residual)
                {
                    // The residual's 8 values of this row group (c's layout at c + %rd22), read together, then added.
                    for (int nt = 0; nt < 4; nt++)
                    {
                        s.AppendLine(CultureInfo.InvariantCulture, $$"""
                                mov.f32 %h{{2 * nt}}, 0f00000000;
                                mov.f32 %h{{2 * nt + 1}}, 0f00000000;
                                @%q{{3 * nt}} ld.global.v2.f32 {%h{{2 * nt}}, %h{{2 * nt + 1}}}, [%rd23+{{nt * 32}}];
                                @%q{{3 * nt + 1}} ld.global.f32 %h{{2 * nt}}, [%rd23+{{nt * 32}}];
                                @%q{{3 * nt + 2}} ld.global.f32 %h{{2 * nt + 1}}, [%rd23+{{nt * 32 + 4}}];
                            """);
                    }

                    for (int nt = 0; nt < 4; nt++)
                    {
                        s.AppendLine(CultureInfo.InvariantCulture, $"""
                                add.f32 %e{2 * nt}, %e{2 * nt}, %h{2 * nt};
                                add.f32 %e{2 * nt + 1}, %e{2 * nt + 1}, %h{2 * nt + 1};
                            """);
                    }
                }

                // Mode 1: pre = acc + bias (stored when aux is given), c = beta·c + gelu(pre).
                for (int nt = 0; nt < 4 && mode == 1; nt++)
                {
                    int c = (mt * 4 + nt) * 4 + half * 2;
                    s.AppendLine(CultureInfo.InvariantCulture, $$"""
                            add.f32 %h{{2 * nt}}, %c{{c}}, %bias{{2 * nt}};
                            add.f32 %h{{2 * nt + 1}}, %c{{c + 1}}, %bias{{2 * nt + 1}};
                            and.pred %p12, %q{{3 * nt}}, %paux;
                            and.pred %p13, %q{{3 * nt + 1}}, %paux;
                            and.pred %p14, %q{{3 * nt + 2}}, %paux;
                            @%p12 st.global.v2.f32 [%rd23+{{nt * 32}}], {%h{{2 * nt}}, %h{{2 * nt + 1}}};
                            @%p13 st.global.f32 [%rd23+{{nt * 32}}], %h{{2 * nt}};
                            @%p14 st.global.f32 [%rd23+{{nt * 32 + 4}}], %h{{2 * nt + 1}};
                        """);
                    for (int j = 0; j < 2; j++)
                    {
                        s.AppendLine(GeluTerms(string.Create(CultureInfo.InvariantCulture, $"%h{2 * nt + j}")));
                        s.AppendLine(CultureInfo.InvariantCulture, $"""
                                add.f32 %t6, %t5, 0f3F800000;
                                mul.f32 %t6, %t6, %h{2 * nt + j};
                                mul.f32 %t6, %t6, 0f3F000000;
                                fma.rn.f32 %e{2 * nt + j}, %e{2 * nt + j}, %beta, %t6;
                            """);
                    }
                }

                // Mode 2: c = beta·c + acc · gelu'(pre).
                for (int nt = 0; nt < 4 && mode == 2; nt++)
                {
                    int c = (mt * 4 + nt) * 4 + half * 2;
                    for (int j = 0; j < 2; j++)
                    {
                        string x = string.Create(CultureInfo.InvariantCulture, $"%h{2 * nt + j}");
                        s.AppendLine(GeluTerms(x));
                        s.AppendLine(CultureInfo.InvariantCulture, $"""
                                add.f32 %t6, %t5, 0f3F800000;
                                mul.f32 %t6, %t6, 0f3F000000;
                                mul.f32 %t7, %t5, %t5;
                                sub.f32 %t7, 0f3F800000, %t7;
                                mul.f32 %t0, %t0, {F(3f * 0.044715f)};
                                add.f32 %t0, %t0, 0f3F800000;
                                mul.f32 %t0, %t0, {F(0.7978845608f)};
                                mul.f32 %t7, %t7, %t0;
                                mul.f32 %t7, %t7, {x};
                                fma.rn.f32 %t6, %t7, 0f3F000000, %t6;
                                mul.f32 %t6, %t6, %c{c + j};
                                fma.rn.f32 %e{2 * nt + j}, %e{2 * nt + j}, %beta, %t6;
                            """);
                    }
                }

                for (int nt = 0; nt < 4; nt++)
                {
                    s.AppendLine(CultureInfo.InvariantCulture, $$"""
                            @%q{{3 * nt}} st.global.v2.f32 [%rd17+{{nt * 32}}], {%e{{2 * nt}}, %e{{2 * nt + 1}}};
                            @%q{{3 * nt + 1}} st.global.f32 [%rd17+{{nt * 32}}], %e{{2 * nt}};
                            @%q{{3 * nt + 2}} st.global.f32 [%rd17+{{nt * 32 + 4}}], %e{{2 * nt + 1}};
                        """);
                }
            }
        }
    }

    // Split k's ordered sum (EmitTensorEpilogue), before the epilogue: under %psplit each block stores its accumulators
    // %c to its slot of p_ws (slot tile · gridDim.z + z; tile = ctaid.y · gridDim.x + ctaid.x), as float4s in thread order
    // (vector j of thread t at (j · 256 + t) · 16 bytes: a warp writes 512 contiguous bytes), then counts itself in p_cnt
    // [tile] (membar, then one atomic, as the few-row products' splits). The other blocks of the tile are done; the last
    // one resets the counter, reads slot 0 into %c and adds slots 1, 2, … in order (8 float4 loads in flight, from L2),
    // then clears %psplit: the epilogue after it is the one of a product without a split. Uses %r22-%r29 and %rd27-%rd31
    // (free after the k loop), %p7 and %p15, %ga / %gb as load registers, and %r11 (the A tiles' shared memory, no
    // longer read) for the block's verdict.
    private static void SplitSum(StringBuilder s, int mts, int threads)
    {
        int vectors = 4 * mts, slotBytes = vectors * 16 * threads, rowBytes = 16 * threads;
        s.AppendLine(CultureInfo.InvariantCulture, $"""
                @!%psplit bra SPLIT_SUMMED;
                ld.param.u64 %rd27, [p_ws];
                cvta.to.global.u64 %rd27, %rd27;
                ld.param.u64 %rd28, [p_cnt];
                cvta.to.global.u64 %rd28, %rd28;
                mov.u32 %r22, %ctaid.x;
                mov.u32 %r23, %ctaid.y;
                mov.u32 %r24, %nctaid.x;
                mad.lo.u32 %r22, %r23, %r24, %r22;
                mov.u32 %r25, %nctaid.z;
                mov.u32 %r26, %ctaid.z;
                mul.wide.u32 %rd29, %r22, 4;
                add.u64 %rd28, %rd28, %rd29;
                mul.wide.u32 %rd29, %r22, %r25;
                mul.lo.u64 %rd29, %rd29, {slotBytes};
                mul.wide.u32 %rd30, %r4, 16;
                add.u64 %rd30, %rd30, %rd27;
                add.u64 %rd29, %rd29, %rd30;
                mul.wide.u32 %rd31, %r26, {slotBytes};
                add.u64 %rd31, %rd31, %rd29;
            """);
        for (int j = 0; j < vectors; j++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $$"""    st.global.v4.f32 [%rd31+{{j * rowBytes}}], {%c{{4 * j}}, %c{{4 * j + 1}}, %c{{4 * j + 2}}, %c{{4 * j + 3}}};""");
        }

        s.AppendLine("""
                membar.gl;
                bar.sync 0;
                setp.eq.u32 %p15, %r4, 0;
                mov.u32 %r27, 0;
                @%p15 atom.global.add.u32 %r27, [%rd28], 1;
                sub.u32 %r28, %r25, 1;
                setp.eq.u32 %p7, %r27, %r28;
                selp.u32 %r29, 1, 0, %p7;
                @%p15 st.shared.u32 [%r11], %r29;
                bar.sync 0;
                ld.shared.u32 %r29, [%r11];
                setp.eq.u32 %p7, %r29, 0;
                @%p7 ret;
                membar.gl;
                @%p15 st.global.u32 [%rd28], 0;
            """);
        for (int j = 0; j < vectors; j++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $$"""    ld.global.cg.v4.f32 {%c{{4 * j}}, %c{{4 * j + 1}}, %c{{4 * j + 2}}, %c{{4 * j + 3}}}, [%rd29+{{j * rowBytes}}];""");
        }

        // Slots 1, 2, …: 8 vectors loaded into %ga / %gb, then added (each element's sum in slot order).
        static string Part(int q, int e) => q < 4
            ? string.Create(CultureInfo.InvariantCulture, $"%ga{4 * q + e}")
            : string.Create(CultureInfo.InvariantCulture, $"%gb{4 * q - 16 + e}");
        static string Load(int q) => string.Join(", ", Part(q, 0), Part(q, 1), Part(q, 2), Part(q, 3));
        s.AppendLine(CultureInfo.InvariantCulture, $"""
                mov.u32 %r26, 1;
            SPLIT_NEXT:
                setp.ge.u32 %p7, %r26, %r25;
                @%p7 bra SPLIT_DONE;
                add.u64 %rd29, %rd29, {slotBytes};
            """);
        for (int first = 0; first < vectors; first += 8)
        {
            for (int q = 0; q < 8; q++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $$"""    ld.global.cg.v4.f32 {{{Load(q)}}}, [%rd29+{{(first + q) * rowBytes}}];""");
            }

            for (int q = 0; q < 8; q++)
            {
                for (int e = 0; e < 4; e++)
                {
                    int c = 4 * (first + q) + e;
                    s.AppendLine(CultureInfo.InvariantCulture, $"    add.f32 %c{c}, %c{c}, {Part(q, e)};");
                }
            }
        }

        s.AppendLine("""
                add.u32 %r26, %r26, 1;
                bra SPLIT_NEXT;
            SPLIT_DONE:
                setp.ne.u32 %psplit, %r25, %r25;
            SPLIT_SUMMED:
            """);
    }

    // Int8 weights: acc · scale[column] (the per-column scales in p_aux).
    // `target` = 2^shift of line `index` (shifts at `shifts`, 4 bytes each); 1 for a line at or past `limit`.
    private static string ShiftScale(string target, string index, string limit, string shifts) => $"""
            setp.lt.u32 %hp, {index}, {limit};
            mov.u32 %hr0, 0;
            mul.wide.u32 %hrd2, {index}, 4;
            add.u64 %hrd2, %hrd2, {shifts};
            @%hp ld.global.s32 %hr0, [%hrd2];
            add.s32 %hr0, %hr0, 127;
            shl.b32 %hr0, %hr0, 23;
            mov.b32 {target}, %hr0;
        """;

    // The float16 products' epilogue scale (once %r42 / %r43 are set, after a split's ordered sum): every accumulator times
    // 2^-(row shift + column shift), as two exact multiplications by powers of two each within float32's normal range
    // (the shifts lie in [-126, 126]). Column shifts in %hr4-11 (this thread's 8 columns), row shifts in %hr12-19.
    private static void UndoShifts(StringBuilder s, int mts)
    {
        for (int nt = 0; nt < 4; nt++)
        {
            for (int j = 0; j < 2; j++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"""
                        add.u32 %hr3, %r43, {nt * 8 + j};
                        setp.lt.u32 %hp, %hr3, %r2;
                        mov.u32 %hr{4 + 2 * nt + j}, 0;
                        mul.wide.u32 %hrd2, %hr3, 4;
                        add.u64 %hrd2, %hrd2, %hrd1;
                        @%hp ld.global.s32 %hr{4 + 2 * nt + j}, [%hrd2];
                    """);
            }
        }

        for (int mt = 0; mt < mts; mt++)
        {
            for (int half = 0; half < 2; half++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"""
                        add.u32 %hr3, %r42, {mt * 16 + half * 8};
                        setp.lt.u32 %hp, %hr3, %r1;
                        mov.u32 %hr{12 + 2 * mt + half}, 0;
                        mul.wide.u32 %hrd2, %hr3, 4;
                        add.u64 %hrd2, %hrd2, %hrd0;
                        @%hp ld.global.s32 %hr{12 + 2 * mt + half}, [%hrd2];
                    """);
                for (int nt = 0; nt < 4; nt++)
                {
                    for (int j = 0; j < 2; j++)
                    {
                        int c = (mt * 4 + nt) * 4 + half * 2 + j;
                        s.AppendLine(CultureInfo.InvariantCulture, $"""
                                add.s32 %hr0, %hr{12 + 2 * mt + half}, %hr{4 + 2 * nt + j};
                                neg.s32 %hr0, %hr0;
                                shr.s32 %hr1, %hr0, 1;
                                sub.s32 %hr2, %hr0, %hr1;
                                add.s32 %hr1, %hr1, 127;
                                shl.b32 %hr1, %hr1, 23;
                                mov.b32 %t0, %hr1;
                                add.s32 %hr2, %hr2, 127;
                                shl.b32 %hr2, %hr2, 23;
                                mov.b32 %t1, %hr2;
                                mul.f32 %c{c}, %c{c}, %t0;
                                mul.f32 %c{c}, %c{c}, %t1;
                            """);
                    }
                }
            }
        }
    }

    // round_panels_bf16: x [m, k] rounded to bfloat16 as a product's tiles round it, in the order they read it: for every 32 of the
    // k values (the last ones filled with zeros) the m rows' one after another, 64 bytes a row. A warp takes 256 values of a row,
    // every load and store a whole line. Grid: x = ⌈m / 8⌉, y = ⌈k / 256⌉.
    private static void RoundPanels(StringBuilder sb)
    {
        const int Lines = 8;
        var s = new StringBuilder();
        for (int i = 0; i < Lines; i++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"""
                    add.u32 %r9, %r7, {TensorK * i};
                    setp.lt.u32 %p1, %r9, %r2;
                    mov.f32 %f{i}, 0f00000000;
                    @%p1 ld.global.f32 %f{i}, [%rd3+{4 * TensorK * i}];
                """);
        }

        for (int i = 0; i < Lines; i++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"""
                    setp.lt.u32 %p1, %r8, %r2;
                    cvt.rn.bf16x2.f32 %r9, %f{Lines}, %f{i};
                    cvt.u16.u32 %h1, %r9;
                    @%p1 st.global.b16 [%rd5], %h1;
                    add.u32 %r8, %r8, {TensorK};
                    add.u64 %rd5, %rd5, %rd6;
                """);
        }

        sb.AppendLine(CultureInfo.InvariantCulture, $$"""
            .visible .entry round_panels_bf16(
                .param .u64 p_x, .param .u64 p_to, .param .u32 p_m, .param .u32 p_k
            )
            {
                .reg .pred %p<3>;
                .reg .b16 %h<2>;
                .reg .b32 %r<12>;
                .reg .f32 %f<{{Lines + 1}}>;
                .reg .b64 %rd<10>;
                ld.param.u64 %rd1, [p_x];
                cvta.to.global.u64 %rd1, %rd1;
                ld.param.u64 %rd2, [p_to];
                cvta.to.global.u64 %rd2, %rd2;
                ld.param.u32 %r1, [p_m];
                ld.param.u32 %r2, [p_k];
                mov.f32 %f{{Lines}}, 0f00000000;
                mov.u32 %r3, %tid.x;
                and.b32 %r4, %r3, 31;
                shr.u32 %r3, %r3, 5;
                mov.u32 %r5, %ctaid.x;
                mad.lo.u32 %r5, %r5, 8, %r3;
                setp.ge.u32 %p2, %r5, %r1;
                @%p2 bra DONE;
                mov.u32 %r6, %ctaid.y;
                mul.lo.u32 %r8, %r6, {{TensorK * Lines}};
                add.u32 %r7, %r8, %r4;
                mul.wide.u32 %rd3, %r5, %r2;
                cvt.u64.u32 %rd4, %r7;
                add.u64 %rd3, %rd3, %rd4;
                shl.b64 %rd3, %rd3, 2;
                add.u64 %rd3, %rd3, %rd1;
                mul.wide.u32 %rd6, %r1, {{2 * TensorK}};
                mul.lo.u32 %r10, %r6, {{Lines}};
                cvt.u64.u32 %rd7, %r10;
                mul.lo.u64 %rd5, %rd7, %rd6;
                mul.wide.u32 %rd8, %r5, {{2 * TensorK}};
                add.u64 %rd5, %rd5, %rd8;
                mul.wide.u32 %rd8, %r4, 2;
                add.u64 %rd5, %rd5, %rd8;
                add.u64 %rd5, %rd5, %rd2;
            {{s}}
            DONE:
                ret;
            }

            """);
    }

    // line_shifts_{rows,cols}_f32: s[b · lines + i] = the shift of line i of batch entry b (grid y): the power of two 2^s
    // that brings the line's largest magnitude into [2^14, 2^15), s = clamp(141 - its exponent bits, -126, 126) (as
    // Vulkan's 16-bit float products and their test reference take it). Element j of line i: x[b · batch + i · ld + j]
    // for rows (contiguous: a warp a line, 8 a block of 256, the lanes' maxima combined through shuffles), x[b · batch +
    // i + j · ld] for columns (a thread a line, neighbouring threads reading neighbouring floats). The largest magnitude is
    // an integer maximum of the bits without their sign: one value whatever the order (rule 86).
    private static void LineShifts(StringBuilder sb, bool contiguous)
    {
        string name = contiguous ? "line_shifts_rows_f32" : "line_shifts_cols_f32";
        string line = contiguous ? "shr.u32 %r5, %r4, 5;\n    shl.b32 %r7, %r7, 3;\n    add.u32 %r7, %r7, %r5;" : "shl.b32 %r7, %r7, 8;\n    add.u32 %r7, %r7, %r4;";
        string start = contiguous ? "mul.wide.u32 %rd6, %r7, %r3;" : "cvt.u64.u32 %rd6, %r7;";
        string step = contiguous ? "mul.wide.u32 %rd6, %r10, 4;" : "mul.wide.u32 %rd6, %r10, %r3;\n    shl.b64 %rd6, %rd6, 2;";
        string reduce = contiguous
            ? string.Concat(new[] { 16, 8, 4, 2, 1 }.Select(o => $"    shfl.sync.bfly.b32 %r11, %r9, {o}, 31, 0xFFFFFFFF;\n    max.u32 %r9, %r9, %r11;\n"))
              + "    setp.ne.u32 %p3, %r6, 0;\n    @%p3 bra DONE;"
            : "";
        sb.AppendLine(CultureInfo.InvariantCulture, $$"""
            .visible .entry {{name}}(
                .param .u64 p_x, .param .u64 p_s, .param .u32 p_lines, .param .u32 p_length, .param .u32 p_ld, .param .u64 p_batch
            )
            {
                .reg .pred %p<4>;
                .reg .b32 %r<16>;
                .reg .b64 %rd<10>;
                ld.param.u64 %rd1, [p_x];
                cvta.to.global.u64 %rd1, %rd1;
                ld.param.u64 %rd2, [p_s];
                cvta.to.global.u64 %rd2, %rd2;
                ld.param.u32 %r1, [p_lines];
                ld.param.u32 %r2, [p_length];
                ld.param.u32 %r3, [p_ld];
                ld.param.u64 %rd3, [p_batch];
                mov.u32 %r4, %tid.x;
                and.b32 %r6, %r4, 31;
                mov.u32 %r7, %ctaid.x;
                {{line}}
                setp.ge.u32 %p1, %r7, %r1;
                {{(contiguous ? "" : "@%p1 bra DONE;")}}
                mov.u32 %r8, %ctaid.y;
                cvt.u64.u32 %rd4, %r8;
                mul.lo.u64 %rd5, %rd4, %rd3;
                {{start}}
                add.u64 %rd5, %rd5, %rd6;
                shl.b64 %rd5, %rd5, 2;
                add.u64 %rd5, %rd5, %rd1;
                mov.u32 %r9, 0;
                mov.u32 %r10, {{(contiguous ? "%r6" : "0")}};
                @%p1 mov.u32 %r10, %r2;
            LOOP:
                setp.ge.u32 %p2, %r10, %r2;
                @%p2 bra REDUCE;
                {{step}}
                add.u64 %rd7, %rd5, %rd6;
                ld.global.u32 %r11, [%rd7];
                and.b32 %r11, %r11, 0x7FFFFFFF;
                max.u32 %r9, %r9, %r11;
                add.u32 %r10, %r10, {{(contiguous ? 32 : 1)}};
                bra LOOP;
            REDUCE:
            {{reduce}}
                @%p1 bra DONE;
                shr.u32 %r12, %r9, 23;
                mov.u32 %r13, 141;
                sub.s32 %r12, %r13, %r12;
                max.s32 %r12, %r12, -126;
                min.s32 %r12, %r12, 126;
                mul.lo.u32 %r13, %r8, %r1;
                add.u32 %r13, %r13, %r7;
                mul.wide.u32 %rd6, %r13, 4;
                add.u64 %rd6, %rd6, %rd2;
                st.global.s32 [%rd6], %r12;
            DONE:
                ret;
            }

            """);
    }

    private static void ColumnScales(StringBuilder s, int mts)
    {
        s.AppendLine("""
                ld.param.u64 %rd25, [p_aux];
                cvta.to.global.u64 %rd25, %rd25;
            """);
        for (int nt = 0; nt < 4; nt++)
        {
            for (int j = 0; j < 2; j++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $$"""
                        mov.f32 %t{{0}}, 0f3F800000;
                        add.u32 %r46, %r43, {{nt * 8 + j}};
                        setp.lt.u32 %p9, %r46, %r2;
                        mul.wide.u32 %rd20, %r46, 4;
                        add.u64 %rd19, %rd25, %rd20;
                        @%p9 ld.global.f32 %t0, [%rd19];
                    """);
                for (int mt = 0; mt < mts; mt++)
                {
                    int c = (mt * 4 + nt) * 4 + j;
                    s.AppendLine(CultureInfo.InvariantCulture, $"mul.f32 %c{c}, %c{c}, %t0;");
                    s.AppendLine(CultureInfo.InvariantCulture, $"mul.f32 %c{c + 2}, %c{c + 2}, %t0;");
                }
            }
        }
    }
}
