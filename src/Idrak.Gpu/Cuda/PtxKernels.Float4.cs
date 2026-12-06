// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;

namespace Idrak.Gpu.Cuda;

// The block-scaled float4 lane's kernels (DescribedPlan.Float4Digits; CudaBackend.Float4.cs): a module of their own per
// plan, declaring the device's architecture-specific target (CudaDeviceLimits.SpecificTarget: mma.sync kind::mxf4nvf4 and
// the E2M1 conversions exist only there), loaded only where the device has the float4 kinds (CudaFeatures.MmaFloat4).
// x's E2M1 digits (DescribedFloat4Quant), then the product (DescribedFloat4Mma): the stored codes are the kind's A as they
// are, each block's power-of-two scale given to the kind as a UE4M3 relative to the weight's largest (its base, checked
// when the weight was uploaded), x's digits the kind's B with their UE4M3 scales, the row's power of two and the base's
// after. Nothing of a weight is written anywhere as values; only x is rounded (XForm.E2M1Blocks16, held to the gate).
internal static partial class PtxKernels
{
    /// <summary>The fewest values of k a stage of the float4 product takes (a tile's stage is whole multiples of it).</summary>
    internal const int Float4LeastStage = 128;

    /// <summary>
    /// A tile shape of the float4 product: warps along W's rows and along x's, each warp's 16-row tiles of W (the kind's
    /// A) and 8-row tiles of x (its B, an even count: their fragments by ldmatrix two tiles at a time), and the values of
    /// k a stage takes (128 or 256; k a multiple of it).
    /// </summary>
    internal readonly record struct Float4Tile(int WarpsW, int WarpsX, int TilesW, int TilesX, int StageValues)
    {
        /// <summary>The block's threads.</summary>
        public int Threads => 32 * WarpsW * WarpsX;

        /// <summary>The weight rows a block computes.</summary>
        public int RowsW => 16 * TilesW * WarpsW;

        /// <summary>The rows of x a block computes (a power of two).</summary>
        public int RowsX => 8 * TilesX * WarpsX;

        /// <summary>A stage's row of x's codes: its values' 4-bit codes and 16 bytes of padding (eight rows' 16 bytes in distinct banks).</summary>
        public int XRow => StageValues / 2 + 16;

        /// <summary>A stage's row of x's scales: a byte a 16 of its values.</summary>
        public int XScales => StageValues / 16;
    }

    /// <summary>
    /// The tile shapes the float4 product is compiled in, each a measured candidate (with and without the pragma, and its
    /// k splits): 64 weight rows by 64 rows of x a block of 8 warps in stages of 256 values (the fastest of K2's 32 x 64,
    /// 64 x 64 and 32 x 32 here, K14's tuning log) and of 128 (half the shared memory: two blocks an SM), and 128 by 64 a
    /// block of 8 in stages of 128 (each warp two tiles of W: x's fragments read once for both). A shape whose shared
    /// memory passes what a block may take here is not compiled.
    /// </summary>
    internal static readonly Float4Tile[] Float4Tiles = [new(4, 2, 1, 4, 256), new(4, 2, 1, 4, 128), new(4, 2, 2, 4, 128)];

    /// <summary>Bytes of a stage of the float4 product in tile shape <paramref name="shape"/> of a row of W (whole pattern blocks).</summary>
    internal static int Float4StageBytes(DescribedPlan p, int shape) => Float4Tiles[shape].StageValues / p.PatternValues * p.PatternBytes;

    // A stage's W rows: the stage's bytes of a row staged from the 16-byte window below its first byte (rows of a multiple
    // of 4 bytes: the window's offset a multiple of 4).
    private static (int Chunks, int Stride) Float4WRow(DescribedPlan p, int shape) => DescribedRow(Float4StageBytes(p, shape), 4);

    // A digit's part of an x stage: its rows of codes, then their scales.
    private static int Float4XDigit(Float4Tile tile) => tile.RowsX * (tile.XRow + tile.XScales);

    private static int Float4Stage(DescribedPlan p, int shape) => Float4Tiles[shape].RowsW * Float4WRow(p, shape).Stride + p.Float4Digits * Float4XDigit(Float4Tiles[shape]);

    /// <summary>Dynamic shared memory of the float4 product in tile shape <paramref name="shape"/>: two stages.</summary>
    internal static int Float4Shared(DescribedPlan p, int shape) => 2 * Float4Stage(p, shape);

    internal static string Float4ModuleName(DescribedPlan p) => string.Create(CultureInfo.InvariantCulture, $"described_{p.Code}_f4");

    internal static string Float4QuantName(DescribedPlan p) => string.Create(CultureInfo.InvariantCulture, $"described_{p.Code}_f4quant");

    // The writers of x that round it to the plan's E2M1 digits as they write it (CudaBackend.Float4.cs): the residual and RMS
    // norm (RegisterNorm's "_v4" kernel, named with that suffix) and the gated activation.
    internal static string Float4NormName(DescribedPlan p) => string.Create(CultureInfo.InvariantCulture, $"described_{p.Code}_f4norm");

    internal static string Float4GatedName(DescribedPlan p) => string.Create(CultureInfo.InvariantCulture, $"described_{p.Code}_f4gated");

    internal static string Float4MmaName(DescribedPlan p, int shape, bool throughput) =>
        string.Create(CultureInfo.InvariantCulture, $"described_{p.Code}_f4mma{Float4Tiles[shape].RowsW}x{Float4Tiles[shape].RowsX}k{Float4Tiles[shape].StageValues}{(throughput ? "_mt" : "")}");

    /// <summary>
    /// The float4 lane's module of <paramref name="p"/> for a device whose architecture-specific target is
    /// <paramref name="target"/> (sm_NNa or sm_NNf): x's digits, the writers of x that round it so as they write it (the
    /// residual and norm, the gated activation), then the product in each tile shape whose shared memory fits
    /// <paramref name="sharedLimit"/> (with the pragma too where <paramref name="features"/> has it). Its PTX ISA the least
    /// its instructions need at that target (8.7 at sm_NNa, 8.8 at sm_NNf, 9.3 with the pragma).
    /// </summary>
    internal static (DescribedKernel[] Kernels, string Source) Float4Module(DescribedPlan p, string target, CudaFeatures features, int sharedLimit)
    {
        bool throughput = (features & CudaFeatures.MmaThroughput) != 0;
        string version = throughput ? "9.3" : target.EndsWith('f') ? "8.8" : "8.7";
        bool before = t_asyncCopy;
        t_asyncCopy = (features & CudaFeatures.AsyncCopy) != 0;
        try
        {
            var sb = new StringBuilder(string.Create(CultureInfo.InvariantCulture,
                $".version {version}\n.target {target}\n.address_size 64\n\n.extern .shared .align 16 .b8 float4_smem[];\n.extern .shared .align 4 .b8 norm_chunks[];\n\n"));
            var kernels = new List<DescribedKernel>();
            int start = sb.Length;
            DescribedFloat4Quant(sb, p);
            kernels.Add(Declared(sb, start, Float4QuantName(p), DescribedRole.Float4Quant, 0, 0));
            start = sb.Length;
            RegisterNorm(sb, Float4NormName(p), residual: true, vector: true, float4: p.Float4Digits);
            kernels.Add(Declared(sb, start, Float4NormName(p) + "_v4", DescribedRole.Float4Norm, 0, 0));
            start = sb.Length;
            DescribedFloat4Quant(sb, p, gated: true);
            kernels.Add(Declared(sb, start, Float4GatedName(p), DescribedRole.Float4Gated, 0, 0));
            for (int shape = 0; shape < Float4Tiles.Length; shape++)
            {
                if (Float4Shared(p, shape) > sharedLimit)
                {
                    continue;
                }

                foreach (bool pragma in throughput ? [false, true] : new[] { false })
                {
                    start = sb.Length;
                    DescribedFloat4Mma(sb, p, shape, pragma);
                    kernels.Add(Declared(sb, start, Float4MmaName(p, shape, pragma), DescribedRole.Float4Mma, 2 * shape + (pragma ? 1 : 0), Float4Shared(p, shape)));
                }
            }

            return ([.. kernels], sb.ToString());
        }
        finally
        {
            t_asyncCopy = before;
        }
    }

    // x's E2M1 digits for the float4 product (XForm.E2M1Blocks16, the proof's emulation the same arithmetic): a block of 256
    // threads a row of x (k a multiple of 32). The row's power of two G = 2^p, p the least with 2^p · 6 · 448 at or above
    // the row's largest magnitude M (from M's bits: p = e − 138, plus 1 where M's fraction passes 0.3125; at least −126; 0
    // for a row of zeros). Each block of 32 values two groups of 16 (values 0 .. 7 with 16 .. 23, and 8 .. 15 with 24 .. 31:
    // the kind's k order, a thread's word 8t .. 8t + 7 values 4t + i and 16 + 4t + i); each digit of a group: a its largest
    // magnitude of the rest, its scale v the UE4M3 at or above a / 6 · 2^-p (rounded up: its 3 fraction bits, a subnormal's
    // 2^-9 steps; at most 448), s = v · G, each value's code the rest times 1 / s (rounded to float32) rounded to E2M1 (to
    // nearest, ties to even, saturated; 0 where s is 0), the rest less the code's number · s (Float4GroupScale,
    // Float4Pair). Thread 4b + j of a group of 8 blocks takes values 4j .. 4j + 3 and 16 + 4j .. of its block (two 16-byte
    // loads): its word of each digit's codes (byte i: value 16 + 4j + i high, 4j + i low); a group's two threads share its
    // largest by one shuffle. q: the digits' planes of codes [m, k / 2], s: their planes of scales [m, k / 16] (a byte
    // each), g: the rows' G [m]. `gated` (the gated activation's writer, Float4GatedName): x is y = act(gate) · up as
    // gated_act_f32 computes it (GatedActivation, kind p_kind), written to p_y by its first pass, which its second reads
    // back (each thread its own values).
    private static void DescribedFloat4Quant(StringBuilder sb, DescribedPlan p, bool gated = false)
    {
        var e = new DescribedEmit();
        int digits = p.Float4Digits;
        var (pointers, values) = gated ? DescribedParameters(e, ["p_gate", "p_up", "p_y", "p_q", "p_s", "p_g"], ["p_m", "p_k", "p_kind"])
            : DescribedParameters(e, ["p_x", "p_q", "p_s", "p_g"], ["p_m", "p_k"]);
        int at0 = gated ? 2 : 0;
        var (x, q, s, g) = (pointers[at0], pointers[at0 + 1], pointers[at0 + 2], pointers[at0 + 3]);
        var (m, k) = (values[0], values[1]);
        string row = e.B(), tid = e.B(), lane = e.B(), warp = e.B(), j = e.B(), blocks = e.B(), first = e.B(), red = e.B();
        e.L($"mov.u32 {row}, %ctaid.x;");
        e.L($"mov.u32 {tid}, %tid.x;");
        e.L($"and.b32 {lane}, {tid}, 31;");
        e.L($"shr.u32 {warp}, {tid}, 5;");
        e.L($"and.b32 {j}, {tid}, 3;");
        e.L($"shr.u32 {first}, {tid}, 2;");
        e.L($"shr.u32 {blocks}, {k}, 5;");
        e.L($"mov.u32 {red}, float4_most;");
        if (gated)
        {
            e.L($"mov.u32 %s_kind, {values[2]};");
        }

        e.L($"{WaitMark}");
        string xRow = e.W(), wide = e.W();
        e.L($"mul.wide.u32 {xRow}, {row}, {k};");
        e.L($"shl.b64 {xRow}, {xRow}, 2;");
        string gateRow = "", upRow = "";
        if (gated)
        {
            (gateRow, upRow) = (e.W(), e.W());
            e.L($"add.u64 {gateRow}, {xRow}, {pointers[0]};");
            e.L($"add.u64 {upRow}, {xRow}, {pointers[1]};");
        }

        e.L($"add.u64 {xRow}, {xRow}, {x};");

        // The byte offset in a row of block b's values 4j .. 4j + 3 (and 16 on: 64 bytes after).
        string Offset(string b)
        {
            string at = e.W(), offset = e.B();
            e.L($"shl.b32 {offset}, {b}, 5;");
            e.L($"mad.lo.u32 {offset}, {j}, 4, {offset};");
            e.L($"mul.wide.u32 {at}, {offset}, 4;");
            return at;
        }

        // The 8 values of block b (values 4j .. 4j + 3 and 16 + 4j .. 16 + 4j + 3) of a row at `from` (`fresh`: written by no
        // earlier part of this kernel, read through the non-coherent cache).
        string[] LoadAt(string from, string offset, bool fresh)
        {
            var v = new string[8];
            for (int i = 0; i < 8; i++)
            {
                v[i] = e.F();
            }

            string at = e.W();
            e.L($"add.u64 {at}, {offset}, {from};");
            string load = fresh ? "ld.global.nc.v4.f32" : "ld.global.v4.f32";
            e.L($"{load} {{{v[0]}, {v[1]}, {v[2]}, {v[3]}}}, [{at}];");
            e.L($"{load} {{{v[4]}, {v[5]}, {v[6]}, {v[7]}}}, [{at}+64];");
            return v;
        }

        // x's 8 values of block b: loaded, or (gated) computed from the gate and up values and written to y.
        int activations = 0;
        string[] Load(string b)
        {
            string offset = Offset(b);
            if (!gated)
            {
                return LoadAt(xRow, offset, fresh: true);
            }

            var (gate, up) = (LoadAt(gateRow, offset, fresh: true), LoadAt(upRow, offset, fresh: true));
            var y = new string[8];
            for (int i = 0; i < 8; i++)
            {
                // act(gate) · up, gated_act_f32's instructions (its registers %f renamed %af, %p %ap; its labels this value's).
                y[i] = e.F();
                e.L($"mov.f32 %af1, {gate[i]};");
                e.L($"mov.f32 %af2, {up[i]};");
                foreach (string line in GatedActivation.Replace("%f", "%af", StringComparison.Ordinal).Replace("%p", "%ap", StringComparison.Ordinal)
                    .Replace("ACT_", string.Create(CultureInfo.InvariantCulture, $"ACT{activations}_"), StringComparison.Ordinal).Split('\n'))
                {
                    if (line.Trim() is { Length: > 0 } text)
                    {
                        if (text.EndsWith(':'))
                        {
                            e.Mark(text[..^1]);
                        }
                        else
                        {
                            e.L($"{text}");
                        }
                    }
                }

                activations++;
                e.L($"mul.f32 {y[i]}, %af5, %af19;");
            }

            string yAt = e.W();
            e.L($"add.u64 {yAt}, {offset}, {xRow};");
            e.L($"st.global.v4.f32 [{yAt}], {{{y[0]}, {y[1]}, {y[2]}, {y[3]}}};");
            e.L($"st.global.v4.f32 [{yAt}+64], {{{y[4]}, {y[5]}, {y[6]}, {y[7]}}};");
            return y;
        }

        // The row's largest magnitude: each thread's blocks, the warp's (redux.sync on the floats' bits: non-negative floats
        // order as their bits do), then the 8 warps' through the kernel's static shared memory (float4_most).
        string most = e.F(), b0 = e.B(), more = e.P();
        string pass1 = e.Label("MOST"), pass1Done = e.Label("MOST_DONE");
        e.L($"mov.f32 {most}, 0f00000000;");
        e.L($"mov.u32 {b0}, {first};");
        e.Mark(pass1);
        e.L($"setp.ge.u32 {more}, {b0}, {blocks};");
        e.L($"@{more} bra {pass1Done};");
        foreach (string v in Load(b0))
        {
            string magnitude = e.F();
            e.L($"abs.f32 {magnitude}, {v};");
            e.L($"max.f32 {most}, {most}, {magnitude};");
        }

        e.L($"add.u32 {b0}, {b0}, 64;");
        e.L($"bra {pass1};");
        e.Mark(pass1Done);
        string bits = e.B(), lead = e.P(), slot = e.B();
        e.L($"mov.b32 {bits}, {most};");
        e.L($"redux.sync.max.u32 {bits}, {bits}, -1;");
        e.L($"setp.eq.u32 {lead}, {lane}, 0;");
        e.L($"mad.lo.u32 {slot}, {warp}, 4, {red};");
        e.L($"@{lead} st.shared.u32 [{slot}], {bits};");
        e.L($"bar.sync 0;");
        string mostBits = e.B();
        e.L($"ld.shared.u32 {mostBits}, [{red}];");
        for (int w = 1; w < 8; w++)
        {
            string other = e.B();
            e.L($"ld.shared.u32 {other}, [{red}+{4 * w}];");
            e.L($"max.u32 {mostBits}, {mostBits}, {other};");
        }

        var (gRow, inverse) = Float4RowScale(e, mostBits);
        string isFirst = e.P(), gAt = e.W();
        e.L($"setp.eq.u32 {isFirst}, {tid}, 0;");
        e.L($"mul.wide.u32 {gAt}, {row}, 4;");
        e.L($"add.u64 {gAt}, {gAt}, {g};");
        e.L($"@{isFirst} st.global.f32 [{gAt}], {gRow};");

        // Each digit's plane bases of this row: codes at q + d · m · k / 2 + row · k / 2, scales at s + d · m · k / 16 + row · k / 16.
        string half = e.B(), sixteenth = e.B(), planeQ = e.W(), planeS = e.W(), qRow = e.W(), sRow = e.W();
        e.L($"shr.u32 {half}, {k}, 1;");
        e.L($"shr.u32 {sixteenth}, {k}, 4;");
        e.L($"mul.wide.u32 {planeQ}, {m}, {half};");
        e.L($"mul.wide.u32 {planeS}, {m}, {sixteenth};");
        e.L($"mul.wide.u32 {qRow}, {row}, {half};");
        e.L($"add.u64 {qRow}, {qRow}, {q};");
        e.L($"mul.wide.u32 {sRow}, {row}, {sixteenth};");
        e.L($"add.u64 {sRow}, {sRow}, {s};");
        string scaleLead = e.P(), group = e.B(), jLow = e.B();
        e.L($"and.b32 {jLow}, {j}, 1;");
        e.L($"setp.eq.u32 {scaleLead}, {jLow}, 0;");
        e.L($"shr.u32 {group}, {j}, 1;");

        string b1 = e.B(), pass2 = e.Label("DIGITS"), pass2Done = e.Label("DIGITS_DONE");
        e.L($"mov.u32 {b1}, {first};");
        e.Mark(pass2);
        e.L($"setp.ge.u32 {more}, {b1}, {blocks};");
        e.L($"@{more} bra {pass2Done};");
        var rest = LoadAt(xRow, Offset(b1), fresh: !gated);                // (gated: the y this thread wrote)
        string wordAt = e.W(), scaleAt = e.W(), off = e.B();
        e.L($"shl.b32 {off}, {b1}, 4;");
        e.L($"mad.lo.u32 {off}, {j}, 4, {off};");
        e.L($"cvt.u64.u32 {wide}, {off};");
        e.L($"add.u64 {wordAt}, {qRow}, {wide};");
        e.L($"shl.b32 {off}, {b1}, 1;");
        e.L($"add.u32 {off}, {off}, {group};");
        e.L($"cvt.u64.u32 {wide}, {off};");
        e.L($"add.u64 {scaleAt}, {sRow}, {wide};");
        for (int d = 0; d < digits; d++)
        {
            // The group's largest magnitude of the rest: the thread's 8, then its partner's (lane ^ 1).
            string a = e.F();
            e.L($"abs.f32 {a}, {rest[0]};");
            for (int i = 1; i < 8; i++)
            {
                string magnitude = e.F();
                e.L($"abs.f32 {magnitude}, {rest[i]};");
                e.L($"max.f32 {a}, {a}, {magnitude};");
            }

            string partner = e.F();
            e.L($"shfl.sync.bfly.b32 {partner}, {a}, 1, 31, -1;");
            e.L($"max.f32 {a}, {a}, {partner};");
            var (scale, reciprocal, none, code) = Float4GroupScale(e, a, inverse, gRow);

            // The codes (byte i: value 16 + 4j + i's high, 4j + i's low), and each value's rest less its code's number · s.
            string word = e.B();
            e.L($"mov.b32 {word}, 0;");
            for (int i = 0; i < 4; i++)
            {
                string packed = Float4Pair(e, rest[4 + i], rest[i], scale, reciprocal, none, update: d < digits - 1), wideByte = e.B();
                e.L($"cvt.u32.u8 {wideByte}, {packed};");
                e.L($"bfi.b32 {word}, {wideByte}, {word}, {8 * i}, 8;");
            }

            string wordD = e.W(), scaleD = e.W();
            if (d == 0)
            {
                (wordD, scaleD) = (wordAt, scaleAt);
            }
            else
            {
                e.L($"add.u64 {wordD}, {wordAt}, {planeQ};");
                e.L($"add.u64 {scaleD}, {scaleAt}, {planeS};");
                (wordAt, scaleAt) = (wordD, scaleD);
            }

            e.L($"st.global.u32 [{wordD}], {word};");
            e.L($"@{scaleLead} st.global.u8 [{scaleD}], {code};");
        }

        e.L($"add.u32 {b1}, {b1}, 64;");
        e.L($"bra {pass2};");
        e.Mark(pass2Done);
        e.L($"ret;");
        string name = gated ? Float4GatedName(p) : Float4QuantName(p);
        string parameters = gated
            ? ".param .u64 p_gate, .param .u64 p_up, .param .u64 p_y, .param .u64 p_q, .param .u64 p_s, .param .u64 p_g, .param .u32 p_m, .param .u32 p_k, .param .u32 p_kind"
            : ".param .u64 p_x, .param .u64 p_q, .param .u64 p_s, .param .u64 p_g, .param .u32 p_m, .param .u32 p_k";
        sb.AppendLine(CultureInfo.InvariantCulture, $$"""
            .visible .entry {{name}}(
                {{parameters}}
            )
            .maxntid 256, 1, 1
            {
                .shared .align 16 .b8 float4_most[32];
            """);
        sb.Append(e.Declarations());
        if (gated)
        {
            sb.AppendLine("    .reg .f32 %af<20>;");
            sb.AppendLine("    .reg .pred %ap<8>;");
            sb.AppendLine("    .reg .b32 %s_kind;");
        }

        sb.Append(e.ToString());
        sb.AppendLine("}");
        sb.AppendLine();
    }

    // A row's power of two G = 2^p from its largest magnitude's bits `mostBits` (XForm.E2M1Blocks16: p the least with G · 6 ·
    // 448 at or above it: its exponent less 138, plus 1 where its fraction passes 0.3125; at least −126; 0 for a row of
    // zeros), and 2^-p.
    private static (string G, string Inverse) Float4RowScale(DescribedEmit e, string mostBits)
    {
        string pw = e.B(), fraction = e.B(), up = e.P(), zero = e.P(), gBits = e.B(), inverseBits = e.B(), gRow = e.F(), inverse = e.F();
        e.L($"shr.u32 {pw}, {mostBits}, 23;");
        e.L($"sub.s32 {pw}, {pw}, 138;");
        e.L($"and.b32 {fraction}, {mostBits}, 8388607;");
        e.L($"setp.gt.u32 {up}, {fraction}, 2621440;");
        e.L($"@{up} add.s32 {pw}, {pw}, 1;");
        e.L($"max.s32 {pw}, {pw}, -126;");
        e.L($"setp.eq.u32 {zero}, {mostBits}, 0;");
        e.L($"@{zero} mov.s32 {pw}, 0;");
        e.L($"add.s32 {gBits}, {pw}, 127;");
        e.L($"shl.b32 {gBits}, {gBits}, 23;");
        e.L($"mov.b32 {gRow}, {gBits};");
        e.L($"sub.s32 {inverseBits}, 127, {pw};");
        e.L($"shl.b32 {inverseBits}, {inverseBits}, 23;");
        e.L($"mov.b32 {inverse}, {inverseBits};");
        return (gRow, inverse);
    }

    // A digit's scale of a group of 16 from `a`, its rest's largest magnitude (XForm.E2M1Blocks16): v the UE4M3 at or above
    // a / 6 · 2^-p (`inverse`: 2^-p; rounded up to its 3 fraction bits, a subnormal's to 2^-9 steps; at most 448), its code,
    // s = v · G (`gRow`), whether s is 0, and 1 / s (rcp.rn). Every kernel that rounds x so takes it from here.
    private static (string Scale, string Reciprocal, string None, string Code) Float4GroupScale(DescribedEmit e, string a, string inverse, string gRow)
    {
        string t = e.F(), normal = e.P(), tBits = e.B(), vNormal = e.F(), steps = e.F(), vSub = e.F(), v = e.F(), vBits = e.B(), code = e.B(), subCode = e.B(), scale = e.F();
        e.L($"div.rn.f32 {t}, {a}, 0f40C00000;");
        e.L($"mul.rn.f32 {t}, {t}, {inverse};");
        e.L($"setp.ge.f32 {normal}, {t}, 0f3C800000;");
        e.L($"mov.b32 {tBits}, {t};");
        e.L($"add.u32 {tBits}, {tBits}, 1048575;");
        e.L($"and.b32 {tBits}, {tBits}, -1048576;");
        e.L($"mov.b32 {vNormal}, {tBits};");
        e.L($"min.f32 {vNormal}, {vNormal}, 0f43E00000;");
        e.L($"mul.rn.f32 {steps}, {t}, 0f44000000;");
        e.L($"cvt.rpi.f32.f32 {steps}, {steps};");
        e.L($"mul.rn.f32 {vSub}, {steps}, 0f3B000000;");
        e.L($"selp.f32 {v}, {vNormal}, {vSub}, {normal};");
        e.L($"mov.b32 {vBits}, {v};");
        e.L($"shr.u32 {code}, {vBits}, 20;");
        e.L($"sub.u32 {code}, {code}, 960;");
        e.L($"cvt.rzi.u32.f32 {subCode}, {steps};");
        e.L($"selp.b32 {code}, {code}, {subCode}, {normal};");
        e.L($"mul.rn.f32 {scale}, {v}, {gRow};");
        string none = e.P(), reciprocal = e.F();
        e.L($"setp.eq.f32 {none}, {scale}, 0f00000000;");
        e.L($"rcp.rn.f32 {reciprocal}, {scale};");
        return (scale, reciprocal, none, code);
    }

    // Two values' codes of a digit in one byte (the value whose rest is `high` in the upper 4 bits): each rest times 1 / s
    // (`reciprocal`; 0 where s is 0: `none`) rounded to E2M1 (to nearest, ties to even, saturated); with `update`, each rest
    // less its code's number · s (`scale`). Every kernel that rounds x so takes its codes from here.
    private static string Float4Pair(DescribedEmit e, string high, string low, string scale, string reciprocal, string none, bool update)
    {
        string lo = e.F(), hi = e.F(), packed = e.C(), h2 = e.B(), hl = e.H(), hh = e.H(), ql = e.F(), qh = e.F(), pl = e.F(), ph = e.F();
        e.L($"mul.rn.f32 {lo}, {low}, {reciprocal};");
        e.L($"mul.rn.f32 {hi}, {high}, {reciprocal};");
        e.L($"@{none} mov.f32 {lo}, 0f00000000;");
        e.L($"@{none} mov.f32 {hi}, 0f00000000;");
        e.L($"cvt.rn.satfinite.e2m1x2.f32 {packed}, {hi}, {lo};");
        if (update)
        {
            e.L($"cvt.rn.f16x2.e2m1x2 {h2}, {packed};");
            e.L($"mov.b32 {{{hl}, {hh}}}, {h2};");
            e.L($"cvt.f32.f16 {ql}, {hl};");
            e.L($"cvt.f32.f16 {qh}, {hh};");
            e.L($"mul.rn.f32 {pl}, {ql}, {scale};");
            e.L($"mul.rn.f32 {ph}, {qh}, {scale};");
            e.L($"sub.rn.f32 {low}, {low}, {pl};");
            e.L($"sub.rn.f32 {high}, {high}, {ph};");
        }

        return packed;
    }
    // RegisterNorm's float4 epilogue (its `float4`: the residual and norm writing x for the float4 lane): after every chunk's
    // outputs are written (each lane's largest magnitude of them in %xm), the row's largest by the warps' redux.sync on its
    // bits and the block's norm_most, the row's G from it (Float4RowScale; thread 0 writes it), then each of the warp's
    // chunks again: a lane's four values (the registers' where one round took the row, else read back from y, this lane's
    // own writes), each digit of its group of 16 (a block of 32 values is 8 lanes: values 0 .. 7 with 16 .. 23 lanes 0, 1, 4
    // and 5, the rest lanes 2, 3, 6 and 7; their largest by two butterflies) by Float4GroupScale and Float4Pair as
    // DescribedFloat4Quant makes it, the lane's four codes and its partner's (lane ^ 4: the values 16 on, the bytes' upper
    // halves) one word that lanes 0 .. 3 of the block write, the group's scale by its first lane. `columns`: RegisterNorm's
    // chunk %r7's columns (%c, %q, %o).
    private static void NormFloat4(StringBuilder b, DescribedEmit e, int digits, Action columns)
    {
        b.AppendLine("F4_MOST:");
        string q = e.W(), s = e.W(), g = e.W();
        foreach (var (register, parameter) in (ReadOnlySpan<(string, string)>)[(q, "p_q"), (s, "p_s"), (g, "p_g")])
        {
            e.L($"ld.param.u64 {register}, [{parameter}];");
            e.L($"cvta.to.global.u64 {register}, {register};");
        }

        string bits = e.B(), lead = e.P(), slot = e.B(), red = e.B();
        e.L($"mov.b32 {bits}, %xm;");
        e.L($"redux.sync.max.u32 {bits}, {bits}, -1;");
        e.L($"setp.eq.u32 {lead}, %r8, 0;");
        e.L($"mov.u32 {red}, norm_most;");
        e.L($"mad.lo.u32 {slot}, %r9, 4, {red};");
        e.L($"@{lead} st.shared.u32 [{slot}], {bits};");
        e.L($"bar.sync 0;");
        string mostBits = e.B(), w = e.B(), past = e.P(), loop = e.Label("F4_WARPS"), loopDone = e.Label("F4_WARPS_DONE");
        e.L($"mov.u32 {mostBits}, 0;");
        e.L($"mov.u32 {w}, 0;");
        e.Mark(loop);
        e.L($"setp.ge.u32 {past}, {w}, %r12;");
        e.L($"@{past} bra {loopDone};");
        string at = e.B(), other = e.B();
        e.L($"mad.lo.u32 {at}, {w}, 4, {red};");
        e.L($"ld.shared.u32 {other}, [{at}];");
        e.L($"max.u32 {mostBits}, {mostBits}, {other};");
        e.L($"add.u32 {w}, {w}, 1;");
        e.L($"bra {loop};");
        e.Mark(loopDone);
        var (gRow, inverse) = Float4RowScale(e, mostBits);
        string isFirst = e.P(), gAt = e.W();
        e.L($"setp.eq.u32 {isFirst}, %r4, 0;");
        e.L($"mul.wide.u32 {gAt}, %r1, 4;");
        e.L($"add.u64 {gAt}, {gAt}, {g};");
        e.L($"@{isFirst} st.global.f32 [{gAt}], {gRow};");

        // Each digit's plane bases of this row (rows %r2, values a row %r3): codes at q + d · rows · cols / 2 + row · cols / 2,
        // scales at s + d · rows · cols / 16 + row · cols / 16; the lane's place in its block of 32.
        string half = e.B(), sixteenth = e.B(), planeQ = e.W(), planeS = e.W(), qRow = e.W(), sRow = e.W();
        e.L($"shr.u32 {half}, %r3, 1;");
        e.L($"shr.u32 {sixteenth}, %r3, 4;");
        e.L($"mul.wide.u32 {planeQ}, %r2, {half};");
        e.L($"mul.wide.u32 {planeS}, %r2, {sixteenth};");
        e.L($"mul.wide.u32 {qRow}, %r1, {half};");
        e.L($"add.u64 {qRow}, {qRow}, {q};");
        e.L($"mul.wide.u32 {sRow}, %r1, {sixteenth};");
        e.L($"add.u64 {sRow}, {sRow}, {s};");
        string l8 = e.B(), group = e.B(), five = e.B(), low = e.P(), groupLead = e.P();
        e.L($"and.b32 {l8}, %r8, 7;");
        e.L($"bfe.u32 {group}, {l8}, 1, 1;");
        e.L($"setp.lt.u32 {low}, {l8}, 4;");
        e.L($"and.b32 {five}, {l8}, 5;");
        e.L($"setp.eq.u32 {groupLead}, {five}, 0;");
        b.Append(e.Take());

        // Four bits a byte: nibbles 0 .. 3 of x into the low halves of bytes 0 .. 3.
        string Spread(string x)
        {
            string t = e.B(), spread = e.B();
            e.L($"shl.b32 {t}, {x}, 8;");
            e.L($"or.b32 {spread}, {x}, {t};");
            e.L($"and.b32 {spread}, {spread}, 16711935;");
            e.L($"shl.b32 {t}, {spread}, 4;");
            e.L($"or.b32 {spread}, {spread}, {t};");
            e.L($"and.b32 {spread}, {spread}, 252645135;");
            return spread;
        }

        // The digits of the chunk at %c0 (%q0: inside the row), its values %v0 .. %v3.
        void Digits()
        {
            string blockOf = e.B(), wordOff = e.B(), scaleOff = e.B(), wide = e.W(), wordAt = e.W(), scaleAt = e.W(), storeWord = e.P(), storeScale = e.P();
            e.L($"shr.u32 {blockOf}, %c0, 5;");
            e.L($"and.b32 {wordOff}, %c0, 15;");
            e.L($"mad.lo.u32 {wordOff}, {blockOf}, 16, {wordOff};");
            e.L($"cvt.u64.u32 {wide}, {wordOff};");
            e.L($"add.u64 {wordAt}, {qRow}, {wide};");
            e.L($"shl.b32 {scaleOff}, {blockOf}, 1;");
            e.L($"add.u32 {scaleOff}, {scaleOff}, {group};");
            e.L($"cvt.u64.u32 {wide}, {scaleOff};");
            e.L($"add.u64 {scaleAt}, {sRow}, {wide};");
            e.L($"and.pred {storeWord}, %q0, {low};");
            e.L($"and.pred {storeScale}, %q0, {groupLead};");
            var rest = new string[4];
            for (int u = 0; u < 4; u++)
            {
                rest[u] = e.F();
                e.L($"mov.f32 {rest[u]}, %v{u};");
            }

            for (int d = 0; d < digits; d++)
            {
                string a = e.F();
                e.L($"abs.f32 {a}, {rest[0]};");
                for (int u = 1; u < 4; u++)
                {
                    string magnitude = e.F();
                    e.L($"abs.f32 {magnitude}, {rest[u]};");
                    e.L($"max.f32 {a}, {a}, {magnitude};");
                }

                foreach (int lanes in (ReadOnlySpan<int>)[1, 4])
                {
                    string partner = e.F();
                    e.L($"shfl.sync.bfly.b32 {partner}, {a}, {lanes}, 31, -1;");
                    e.L($"max.f32 {a}, {a}, {partner};");
                }

                var (scale, reciprocal, none, code) = Float4GroupScale(e, a, inverse, gRow);
                bool update = d < digits - 1;
                string first = Float4Pair(e, rest[1], rest[0], scale, reciprocal, none, update), second = Float4Pair(e, rest[3], rest[2], scale, reciprocal, none, update);
                string low2 = e.B(), high2 = e.B(), nibbles = e.B(), partnerNibbles = e.B(), word = e.B();
                e.L($"cvt.u32.u8 {low2}, {first};");
                e.L($"cvt.u32.u8 {high2}, {second};");
                e.L($"shl.b32 {high2}, {high2}, 8;");
                e.L($"or.b32 {nibbles}, {low2}, {high2};");
                e.L($"shfl.sync.bfly.b32 {partnerNibbles}, {nibbles}, 4, 31, -1;");
                string mine = Spread(nibbles), theirs = Spread(partnerNibbles);
                e.L($"shl.b32 {theirs}, {theirs}, 4;");
                e.L($"or.b32 {word}, {mine}, {theirs};");
                if (d > 0)
                {
                    e.L($"add.u64 {wordAt}, {wordAt}, {planeQ};");
                    e.L($"add.u64 {scaleAt}, {scaleAt}, {planeS};");
                }

                e.L($"@{storeWord} st.global.u32 [{wordAt}], {word};");
                e.L($"@{storeScale} st.global.u8 [{scaleAt}], {code};");
            }

            b.Append(e.Take());
        }

        // One round: the warp's chunk's values still in its registers.
        b.AppendLine("setp.gt.u32 %p4, %r6, %r12;");
        b.AppendLine("@%p4 bra F4_AGAIN;");
        b.AppendLine("setp.ge.u32 %p5, %r9, %r6;");
        b.AppendLine("@%p5 bra DONE;");
        b.AppendLine("mov.u32 %r7, %r9;");
        columns();
        Digits();
        b.AppendLine("bra DONE;");
        b.AppendLine("F4_AGAIN:");
        b.AppendLine("mov.u32 %r7, %r9;");
        b.AppendLine("F4_ROUND:");
        b.AppendLine("setp.ge.u32 %p5, %r7, %r6;");
        b.AppendLine("@%p5 bra DONE;");
        columns();
        for (int u = 0; u < 4; u++)
        {
            b.AppendLine(CultureInfo.InvariantCulture, $"mov.f32 %v{u}, {Zero};");
        }

        b.AppendLine("add.u64 %rd8, %rd6, %o0;");
        b.AppendLine("@%q0 ld.global.v4.f32 {%v0, %v1, %v2, %v3}, [%rd8];");
        Digits();
        b.AppendLine("add.u32 %r7, %r7, %r12;");
        b.AppendLine("bra F4_ROUND;");
    }

    // The float4 product (prompts; DescribedPlan.Float4Digits): y [m, n] = (Σ over k of the kind's products) · G(row of x)
    // · 2^(base − one − 8), by mma.sync m16n8k64 kind::mxf4nvf4 block_scale scale_vec::4X (E2M1 by E2M1, UE4M3 scales a 16
    // of k on both sides, float32 sums). A: each lane's words of rows g and g + 8 of each 16-row tile as stored (values
    // 4t + i and 16 + 4t + i of a block of 32: DescribedPlan.Float4Codes), its scale the block's code e as the UE4M3 of
    // 2^(e − base + 8) (exact: the weight's span checked within 17 when uploaded; a block below it is all zeros, at most 2^8
    // for a block above the base the same), lane t = 0 giving row g's, t = 1 row g + 8's. B: x's digits (DescribedFloat4Quant)
    // the words of row g of each 8-row tile at 4t and 16 + 4t of each 32 bytes (two tiles' four by one ldmatrix), their 4
    // scale bytes of the 64 values; every digit's product into the same sums. W's rows (their stage's bytes as stored, from
    // the 16-byte window below) and x's digits staged in two stages of the tile's values (cp.async where the device has it);
    // k split over the grid's z (each split p_per stages, its outputs into y's plane z). Each output's sums in k's order and
    // the digits' order within 64 values.
    private static void DescribedFloat4Mma(StringBuilder sb, DescribedPlan p, int shape, bool throughput)
    {
        var tile = Float4Tiles[shape];
        var e = new DescribedEmit();
        int threads = tile.Threads, rowsW = tile.RowsW, rowsX = tile.RowsX, digits = p.Float4Digits, stageBytes = Float4StageBytes(p, shape);
        int xRowBytes = tile.XRow, xScales = tile.XScales, lines = tile.StageValues / 32, codeBytes = tile.StageValues / 2;
        var (chunks, stride) = Float4WRow(p, shape);
        int wStage = rowsW * stride, xDigit = Float4XDigit(tile), stage = Float4Stage(p, shape), perPass = threads / lines;
        if (rowsX % perPass != 0 || (rowsX & (rowsX - 1)) != 0 || tile.TilesX % 2 != 0)
        {
            throw new InvalidOperationException($"A float4 tile of {rowsX} rows of x by {threads} threads: its copies do not take whole rows a pass, or its x tiles are not pairs.");
        }

        var (pointers, values) = DescribedParameters(e, ["p_q", "p_s", "p_g", "p_w", "p_y"], ["p_m", "p_n", "p_k", "p_rb", "p_per", "p_base", "p_f"]);
        var (q, s, gx, w, y) = (pointers[0], pointers[1], pointers[2], pointers[3], pointers[4]);
        var (m, n, k, rb, per, baseCode, fBits) = (values[0], values[1], values[2], values[3], values[4], values[5], values[6]);
        string tid = e.B(), lane = e.B(), warp = e.B(), g = e.B(), t = e.B(), wa = e.B(), wb = e.B(), n0 = e.B(), m0 = e.B(), z = e.B(), smem = e.B();
        e.L($"mov.u32 {tid}, %tid.x;");
        e.L($"and.b32 {lane}, {tid}, 31;");
        e.L($"shr.u32 {warp}, {tid}, 5;");
        e.L($"shr.u32 {g}, {lane}, 2;");
        e.L($"and.b32 {t}, {lane}, 3;");
        e.L($"rem.u32 {wa}, {warp}, {tile.WarpsW};");
        e.L($"div.u32 {wb}, {warp}, {tile.WarpsW};");
        e.L($"mov.u32 {n0}, %ctaid.x;");
        e.L($"mul.lo.u32 {n0}, {n0}, {rowsW};");
        e.L($"mov.u32 {m0}, %ctaid.y;");
        e.L($"mul.lo.u32 {m0}, {m0}, {rowsX};");
        e.L($"mov.u32 {z}, %ctaid.z;");
        e.L($"mov.u32 {smem}, float4_smem;");

        // This split's stages [sp0, sp1).
        string all = e.B(), sp0 = e.B(), sp1 = e.B(), lastRow = e.B(), lastX = e.B();
        e.L($"div.u32 {all}, {k}, {tile.StageValues};");
        e.L($"mul.lo.u32 {sp0}, {z}, {per};");
        e.L($"add.u32 {sp1}, {sp0}, {per};");
        e.L($"min.u32 {sp1}, {sp1}, {all};");
        e.L($"sub.u32 {lastRow}, {n}, 1;");
        e.L($"sub.u32 {lastX}, {m}, 1;");
        var wCopies = DescribedCopies(e, tid, threads, rowsW, chunks, stride, n0, n, lastRow, rb, w);

        // x's codes: each thread line (tid mod lines) of rows (tid / lines) + perPass · i of each digit (rows past x's read as
        // zeros); the scales: index tid + threads · j over the digits' rows.
        string half = e.B(), sixteenth = e.B(), planeQ = e.W(), planeS = e.W(), line = e.B(), row0 = e.B(), dst0 = e.B();
        e.L($"shr.u32 {half}, {k}, 1;");
        e.L($"shr.u32 {sixteenth}, {k}, 4;");
        e.L($"mul.wide.u32 {planeQ}, {m}, {half};");
        e.L($"mul.wide.u32 {planeS}, {m}, {sixteenth};");
        e.L($"and.b32 {line}, {tid}, {lines - 1};");
        e.L($"shl.b32 {line}, {line}, 4;");
        e.L($"shr.u32 {row0}, {tid}, {System.Numerics.BitOperations.Log2((uint)lines)};");
        e.L($"mad.lo.u32 {dst0}, {row0}, {xRowBytes}, {line};");
        int passes = rowsX / perPass;
        var codeSrc = new string[passes];
        var codeSize = new string[passes];
        for (int i = 0; i < passes; i++)
        {
            string r = e.B(), inside = e.P(), lineWide = e.W();
            (codeSrc[i], codeSize[i]) = (e.W(), e.B());
            e.L($"add.u32 {r}, {m0}, {row0};");
            e.L($"add.u32 {r}, {r}, {perPass * i};");
            e.L($"setp.lt.u32 {inside}, {r}, {m};");
            e.L($"selp.u32 {codeSize[i]}, 16, 0, {inside};");
            e.L($"min.u32 {r}, {r}, {lastX};");
            e.L($"mul.wide.u32 {codeSrc[i]}, {r}, {half};");
            e.L($"add.u64 {codeSrc[i]}, {codeSrc[i]}, {q};");
            e.L($"cvt.u64.u32 {lineWide}, {line};");
            e.L($"add.u64 {codeSrc[i]}, {codeSrc[i]}, {lineWide};");
        }

        int scaleItems = digits * rowsX, scaleCopies = (scaleItems + threads - 1) / threads;
        var scaleCopy = new (string Valid, string Src, string Size, string Dst)[scaleCopies];
        for (int jj = 0; jj < scaleCopies; jj++)
        {
            string index = e.B(), valid = e.P(), r = e.B(), dg = e.B(), inside = e.P(), src = e.W(), size = e.B(), dst = e.B(), plane = e.W(), wideD = e.W();
            e.L($"add.u32 {index}, {tid}, {threads * jj};");
            e.L($"setp.lt.u32 {valid}, {index}, {scaleItems};");
            e.L($"and.b32 {r}, {index}, {rowsX - 1};");
            e.L($"shr.u32 {dg}, {index}, {System.Numerics.BitOperations.Log2((uint)rowsX)};");
            e.L($"mad.lo.u32 {dst}, {dg}, {xDigit}, {rowsX * xRowBytes};");
            e.L($"mad.lo.u32 {dst}, {r}, {xScales}, {dst};");
            e.L($"add.u32 {r}, {r}, {m0};");
            e.L($"setp.lt.u32 {inside}, {r}, {m};");
            e.L($"selp.u32 {size}, {xScales}, 0, {inside};");
            e.L($"min.u32 {r}, {r}, {lastX};");
            e.L($"mul.wide.u32 {src}, {r}, {sixteenth};");
            e.L($"add.u64 {src}, {src}, {s};");
            e.L($"cvt.u64.u32 {wideD}, {dg};");
            e.L($"mul.lo.u64 {plane}, {planeS}, {wideD};");
            e.L($"add.u64 {src}, {src}, {plane};");
            scaleCopy[jj] = (valid, src, size, dst);
        }

        // Each digit's plane of codes past the first's.
        var planeQOf = new string[digits];
        for (int d = 1; d < digits; d++)
        {
            planeQOf[d] = e.W();
            e.L($"mul.lo.u64 {planeQOf[d]}, {planeQ}, {d};");
        }

        void IssueW(string which, string at)
        {
            string first = e.W(), to = e.B();
            e.L($"mul.wide.u32 {first}, {which}, {stageBytes};");
            e.L($"add.u32 {to}, {smem}, {at};");
            DescribedIssue(e, wCopies, first, to);
        }

        void IssueX(string which, string at)
        {
            string codeOff = e.W(), scaleOff = e.W(), to = e.B(), dst = e.B();
            e.L($"mul.wide.u32 {codeOff}, {which}, {codeBytes};");
            e.L($"mul.wide.u32 {scaleOff}, {which}, {xScales};");
            e.L($"add.u32 {to}, {smem}, {at};");
            e.L($"add.u32 {to}, {to}, {wStage};");
            e.L($"add.u32 {dst}, {to}, {dst0};");
            for (int i = 0; i < passes; i++)
            {
                string first = e.W();
                e.L($"add.u64 {first}, {codeSrc[i]}, {codeOff};");
                for (int d = 0; d < digits; d++)
                {
                    string src = first;
                    if (d > 0)
                    {
                        src = e.W();
                        e.L($"add.u64 {src}, {first}, {planeQOf[d]};");
                    }

                    e.Copy(null, $"{dst}+{d * xDigit + perPass * i * xRowBytes}", src, 16, codeSize[i]);
                }
            }

            foreach (var (valid, src0, size, dst0s) in scaleCopy)
            {
                string src = e.W(), scaleTo = e.B();
                e.L($"add.u64 {src}, {src0}, {scaleOff};");
                e.L($"add.u32 {scaleTo}, {to}, {dst0s};");
                e.Copy(valid, scaleTo, src, xScales, size, xScales == 16 ? "cg" : "ca");
            }
        }

        // The lane's A rows (16 ia + 8 h + g of the warp's), their global rows' first bytes and staged rows' offsets; its
        // ldmatrix row of B (x row 8 · (2 · pair + (lane >> 4)) + (lane & 7) of the warp's, byte 16 · ((lane >> 3) & 1) of
        // the 32 of 64 values: matrices (tile 2 pair, values 0 .. 31), (2 pair, 32 .. 63), (2 pair + 1, ...), ...) and its
        // scale row (x row 8 jx + g); lane t's scale row of A (t odd: g + 8's).
        string wRow0 = e.B(), xRow0 = e.B();
        e.L($"mul.lo.u32 {wRow0}, {wa}, {16 * tile.TilesW};");
        e.L($"mul.lo.u32 {xRow0}, {wb}, {8 * tile.TilesX};");
        int aRows = 2 * tile.TilesW;
        var aAt = new string[aRows];
        var aOff = new string[aRows];
        for (int ar = 0; ar < aRows; ar++)
        {
            string r = e.B();
            (aAt[ar], aOff[ar]) = (e.W(), e.B());
            e.L($"add.u32 {aOff[ar]}, {wRow0}, {g};");
            e.L($"add.u32 {aOff[ar]}, {aOff[ar]}, {16 * (ar / 2) + 8 * (ar % 2)};");
            e.L($"add.u32 {r}, {n0}, {aOff[ar]};");
            e.L($"min.u32 {r}, {r}, {lastRow};");
            e.L($"mul.wide.u32 {aAt[ar]}, {r}, {rb};");
            e.L($"add.u64 {aAt[ar]}, {aAt[ar]}, {w};");
            e.L($"mul.lo.u32 {aOff[ar]}, {aOff[ar]}, {stride};");
        }

        string bOff = e.B(), sbOff = e.B(), odd = e.P(), t4 = e.B(), baseLess = e.B(), tmp = e.B();
        e.L($"and.b32 {bOff}, {lane}, 7;");
        e.L($"shr.u32 {tmp}, {lane}, 4;");
        e.L($"mad.lo.u32 {bOff}, {tmp}, 8, {bOff};");
        e.L($"add.u32 {bOff}, {bOff}, {xRow0};");
        e.L($"mad.lo.u32 {bOff}, {bOff}, {xRowBytes}, {wStage};");
        e.L($"shr.u32 {tmp}, {lane}, 3;");
        e.L($"and.b32 {tmp}, {tmp}, 1;");
        e.L($"mad.lo.u32 {bOff}, {tmp}, 16, {bOff};");
        e.L($"add.u32 {sbOff}, {xRow0}, {g};");
        e.L($"mad.lo.u32 {sbOff}, {sbOff}, {xScales}, {wStage + rowsX * xRowBytes};");
        e.L($"shl.b32 {t4}, {t}, 2;");
        string tLow = e.B();
        e.L($"and.b32 {tLow}, {t}, 1;");
        e.L($"setp.ne.u32 {odd}, {tLow}, 0;");
        e.L($"sub.s32 {baseLess}, {baseCode}, 8;");

        var acc = new string[tile.TilesW * tile.TilesX * 4];
        for (int c = 0; c < acc.Length; c++)
        {
            acc[c] = e.F();
            e.L($"mov.f32 {acc[c]}, 0f00000000;");
        }

        // The pipeline over stages: the first stage's weights (which no kernel writes) on their way before the wait for the
        // kernels before (x is theirs).
        string i0 = e.B(), so = e.B(), none = e.P(), noFirst = e.Label("NO_FIRST"), noFirstX = e.Label("NO_FIRST_X");
        string loop = e.Label("STAGE"), done = e.Label("STAGES_DONE");
        e.L($"mov.u32 {i0}, {sp0};");
        e.L($"mov.u32 {so}, 0;");
        e.L($"setp.ge.u32 {none}, {i0}, {sp1};");
        e.L($"@{none} bra {noFirst};");
        IssueW(i0, so);
        e.Mark(noFirst);
        e.L($"{WaitMark}");
        e.L($"@{none} bra {noFirstX};");
        IssueX(i0, so);
        e.Mark(noFirstX);
        e.Commit();

        e.Mark(loop);
        string past = e.P(), next = e.B(), soNext = e.B(), last = e.P(), noNext = e.Label("NO_NEXT");
        e.L($"setp.ge.u32 {past}, {i0}, {sp1};");
        e.L($"@{past} bra {done};");
        e.L($"add.u32 {next}, {i0}, 1;");
        e.L($"sub.u32 {soNext}, {stage}, {so};");
        e.L($"setp.ge.u32 {last}, {next}, {sp1};");
        e.L($"@{last} bra {noNext};");
        IssueW(next, soNext);
        IssueX(next, soNext);
        e.Mark(noNext);
        e.Commit();
        e.WaitGroup(1);
        e.L($"bar.sync 0;");

        // This stage's staged rows: each A row's first byte (its window's offset), at the lane's 4t; each tile's scale row.
        var rowAt = new string[aRows];
        var rowAtT = new string[aRows];
        for (int ar = 0; ar < aRows; ar++)
        {
            string first = e.W(), offset = e.B();
            (rowAt[ar], rowAtT[ar]) = (e.B(), e.B());
            e.L($"mul.wide.u32 {first}, {i0}, {stageBytes};");
            e.L($"add.u64 {first}, {first}, {aAt[ar]};");
            e.L($"cvt.u32.u64 {offset}, {first};");
            e.L($"and.b32 {offset}, {offset}, 15;");
            e.L($"add.u32 {rowAt[ar]}, {smem}, {so};");
            e.L($"add.u32 {rowAt[ar]}, {rowAt[ar]}, {aOff[ar]};");
            e.L($"add.u32 {rowAt[ar]}, {rowAt[ar]}, {offset};");
            e.L($"add.u32 {rowAtT[ar]}, {rowAt[ar]}, {t4};");
        }

        var scaleRow = new string[tile.TilesW];
        for (int ia = 0; ia < tile.TilesW; ia++)
        {
            scaleRow[ia] = e.B();
            e.L($"selp.b32 {scaleRow[ia]}, {rowAt[2 * ia + 1]}, {rowAt[2 * ia]}, {odd};");
        }

        string bAt = e.B(), sbAt = e.B();
        e.L($"add.u32 {bAt}, {smem}, {so};");
        e.L($"add.u32 {sbAt}, {bAt}, {sbOff};");
        e.L($"add.u32 {bAt}, {bAt}, {bOff};");

        // Block jb's word of codes of an A row (its byte's place in the stage, aligned or from two words), and its scale as the
        // kind's UE4M3.
        string Word(int ar, int jb)
        {
            int u = 32 * jb, at = u / p.PatternValues * p.PatternBytes + p.Float4Codes[u % p.PatternValues / 32], r = at & 3;
            string word = e.B();
            if (r == 0)
            {
                e.L($"ld.shared.u32 {word}, [{rowAtT[ar]}+{at}];");
                return word;
            }

            string lo = e.B(), hi = e.B();
            e.L($"ld.shared.u32 {lo}, [{rowAtT[ar]}+{at - r}];");
            e.L($"ld.shared.u32 {hi}, [{rowAtT[ar]}+{at - r + 4}];");
            e.L($"prmt.b32 {word}, {lo}, {hi}, {r | (r + 1) << 4 | (r + 2) << 8 | (r + 3) << 12};");
            return word;
        }

        string Scale(int ia, int jb)
        {
            int u = 32 * jb, at = u / p.PatternValues * p.PatternBytes + p.Float4Scales[u % p.PatternValues / 32];
            string code = e.B(), exponent = e.B(), normal = e.B(), sub = e.B(), shift = e.B(), isNormal = e.P(), isSub = e.P(), result = e.B();
            e.L($"ld.shared.u8 {code}, [{scaleRow[ia]}+{at}];");
            if (p.Float4ScaleBits < 8)
            {
                e.L($"and.b32 {code}, {code}, {(1 << p.Float4ScaleBits) - 1};");
            }

            e.L($"sub.s32 {exponent}, {code}, {baseLess};");
            e.L($"min.s32 {exponent}, {exponent}, 8;");
            e.L($"add.s32 {normal}, {exponent}, 7;");
            e.L($"shl.b32 {normal}, {normal}, 3;");
            e.L($"add.s32 {shift}, {exponent}, 9;");
            e.L($"max.s32 {shift}, {shift}, 0;");
            e.L($"shl.b32 {sub}, 1, {shift};");
            e.L($"setp.ge.s32 {isNormal}, {exponent}, -6;");
            e.L($"setp.ge.s32 {isSub}, {exponent}, -9;");
            e.L($"selp.b32 {sub}, {sub}, 0, {isSub};");
            e.L($"selp.b32 {result}, {normal}, {sub}, {isNormal};");
            return result;
        }

        for (int ss = 0; ss < tile.StageValues / 64; ss++)
        {
            var a = new string[tile.TilesW][];
            var sa = new string[tile.TilesW];
            for (int ia = 0; ia < tile.TilesW; ia++)
            {
                a[ia] = [Word(2 * ia, 2 * ss), Word(2 * ia + 1, 2 * ss), Word(2 * ia, 2 * ss + 1), Word(2 * ia + 1, 2 * ss + 1)];
                sa[ia] = e.B();
                e.L($"prmt.b32 {sa[ia]}, {Scale(ia, 2 * ss)}, {Scale(ia, 2 * ss + 1)}, 17408;");
            }

            for (int d = 0; d < digits; d++)
            {
                for (int pair = 0; pair < tile.TilesX / 2; pair++)
                {
                    string[] bm = [e.B(), e.B(), e.B(), e.B()];
                    e.L($"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{bm[0]}, {bm[1]}, {bm[2]}, {bm[3]}}}, [{bAt}+{d * xDigit + 16 * pair * xRowBytes + 32 * ss}];");
                    for (int half2 = 0; half2 < 2; half2++)
                    {
                        int jx = 2 * pair + half2;
                        string sbw = e.B();
                        e.L($"ld.shared.u32 {sbw}, [{sbAt}+{d * xDigit + 8 * jx * xScales + 4 * ss}];");
                        for (int ia = 0; ia < tile.TilesW; ia++)
                        {
                            int c0 = (ia * tile.TilesX + jx) * 4;
                            string cs = $"{{{acc[c0]}, {acc[c0 + 1]}, {acc[c0 + 2]}, {acc[c0 + 3]}}}";
                            e.L($"mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {cs}, {{{a[ia][0]}, {a[ia][1]}, {a[ia][2]}, {a[ia][3]}}}, {{{bm[2 * half2]}, {bm[2 * half2 + 1]}}}, {cs}, {sa[ia]}, {{0, 0}}, {sbw}, {{0, 0}};");
                        }
                    }
                }
            }
        }

        e.L($"bar.sync 0;");
        e.L($"mov.u32 {so}, {soNext};");
        e.L($"mov.u32 {i0}, {next};");
        e.L($"bra {loop};");
        e.Mark(done);
        e.WaitGroup(0);

        // The outputs: tile (ia, jx)'s value c at x row m0 + xRow0 + 8 jx + 2t + (c & 1), weight row n0 + wRow0 + 16 ia +
        // 8 (c >> 1) + g; times the x row's G and the weight's 2^(base − one − 8), into plane z of y.
        string factor = e.F(), yPlane = e.W(), target = e.W(), zWide = e.W();
        e.L($"mov.b32 {factor}, {fBits};");
        e.L($"mul.wide.u32 {yPlane}, {m}, {n};");
        e.L($"shl.b64 {yPlane}, {yPlane}, 2;");
        e.L($"cvt.u64.u32 {zWide}, {z};");
        e.L($"mul.lo.u64 {target}, {yPlane}, {zWide};");
        e.L($"add.u64 {target}, {target}, {y};");
        var rowX = new string[tile.TilesX, 2];
        var inX = new string[tile.TilesX, 2];
        var gOf = new string[tile.TilesX, 2];
        for (int jx = 0; jx < tile.TilesX; jx++)
        {
            for (int cx = 0; cx < 2; cx++)
            {
                string r = e.B(), inside = e.P(), gv = e.F(), at = e.W();
                e.L($"add.u32 {r}, {m0}, {xRow0};");
                e.L($"mad.lo.u32 {r}, {t}, 2, {r};");
                e.L($"add.u32 {r}, {r}, {8 * jx + cx};");
                e.L($"setp.lt.u32 {inside}, {r}, {m};");
                e.L($"mov.f32 {gv}, 0f00000000;");
                e.L($"mul.wide.u32 {at}, {r}, 4;");
                e.L($"add.u64 {at}, {at}, {gx};");
                e.L($"@{inside} ld.global.nc.f32 {gv}, [{at}];");
                (rowX[jx, cx], inX[jx, cx], gOf[jx, cx]) = (r, inside, gv);
            }
        }

        for (int ia = 0; ia < tile.TilesW; ia++)
        {
            for (int h = 0; h < 2; h++)
            {
                string colW = e.B(), inW = e.P(), colWide = e.W();
                e.L($"add.u32 {colW}, {n0}, {wRow0};");
                e.L($"add.u32 {colW}, {colW}, {g};");
                e.L($"add.u32 {colW}, {colW}, {16 * ia + 8 * h};");
                e.L($"setp.lt.u32 {inW}, {colW}, {n};");
                e.L($"cvt.u64.u32 {colWide}, {colW};");
                for (int jx = 0; jx < tile.TilesX; jx++)
                {
                    for (int cx = 0; cx < 2; cx++)
                    {
                        string inside = e.P(), at = e.W(), value = e.F();
                        e.L($"and.pred {inside}, {inX[jx, cx]}, {inW};");
                        e.L($"mul.wide.u32 {at}, {rowX[jx, cx]}, {n};");
                        e.L($"add.u64 {at}, {at}, {colWide};");
                        e.L($"shl.b64 {at}, {at}, 2;");
                        e.L($"add.u64 {at}, {at}, {target};");
                        e.L($"mul.rn.f32 {value}, {acc[(ia * tile.TilesX + jx) * 4 + 2 * h + cx]}, {gOf[jx, cx]};");
                        e.L($"mul.rn.f32 {value}, {value}, {factor};");
                        e.L($"@{inside} st.global.f32 [{at}], {value};");
                    }
                }
            }
        }

        e.L($"ret;");
        string head = throughput ? ThroughputPragma : "";
        sb.AppendLine(CultureInfo.InvariantCulture, $$"""
            .visible .entry {{Float4MmaName(p, shape, throughput)}}(
                .param .u64 p_q, .param .u64 p_s, .param .u64 p_g, .param .u64 p_w, .param .u64 p_y,
                .param .u32 p_m, .param .u32 p_n, .param .u32 p_k, .param .u32 p_rb, .param .u32 p_per, .param .u32 p_base, .param .u32 p_f
            )
            .maxntid {{threads}}, 1, 1
            {
            {{head}}
            """);
        sb.Append(e.Declarations());
        sb.Append(e.ToString());
        sb.AppendLine("}");
        sb.AppendLine();
    }
}
