// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Numerics;
using Idrak.Gpu.Abstractions;

namespace Idrak.Gpu.Hip;

// The digits lane: a stored product's rows of W against x as int8 digits, by the dot products of four bytes (taken only
// where the device's family has them, GcnFeatures.Dot, and the type's plan reads so, HipTypePlan.DigitsReason).
//
// x_digits_d{D}_c{C}: x [m, k] (k whole blocks of 32 values) rounded as ProductPrecision's XForm.Int8Blocks takes it (as the
// device proof rounds it, in Vulkan's XDigitFormat's layout): each block's scale its largest magnitude / 127 and its inverse
// 127 / that (both correctly rounded; 0 for a block of zeros; a block holding a NaN has a NaN scale, so its products are
// NaN), each value's first digit rint(x · inverse) within ±127 (ties to even), each next digit the rest times 254 so
// rounded, every operation float32 and rounded on its own. Written: the digits [D, m, k] as bytes (digit d of row r, value j
// at byte (d · m + r) · k + j, four to a word), the scales [m, k / 32] and (C 16 or 32) the chunk sums [m, k / C], each
// chunk's digits summed apart in int32 and joined d₁ + d₂ / 254 (the division correctly rounded, the addition once). A block
// a thread, a row's blocks over the block's 256 threads in rounds with every lane on (a thread past the row's blocks
// reading its last and storing nothing: EXEC narrowed for the stores alone, so no register of a round is kept to the next),
// the rows over the grid.
//
// described_digits_{plan}_m{R}_l{L}_d{D}: the few-row kernel's shape (R rows of x a launch, L lanes a row of W, a lane a
// pattern, the row's lanes summed by the LDS tree) over x's digits: each chunk of a pattern (HipTypePlan.DigitsChunk values,
// each factor's number the same over it) as its values' codes made int8 (number plus code offset) four to a word, each
// digit's int32 sum of the chunk by v_dot4_i32_i8 (gfx11's and gfx12's v_dot4_i32_iu8 with both sources signed), joined
// s₁ + s₂ / 254, then the chunk's term: its scales' product times its block's x scale times the joined sum, less (or plus)
// its minimums' product times the x scale times x's chunk sum, added to the row's sum in the pattern's order.
internal static partial class GcnKernels
{
    /// <summary>The name of the kernel rounding x to <paramref name="digits"/> int8 digits with chunk sums of <paramref name="chunk"/> values (0: none).</summary>
    internal static string XDigitsName(int digits, int chunk) => string.Create(CultureInfo.InvariantCulture, $"x_digits_d{digits}_c{chunk}");

    /// <summary>The x digits kernel's pointers and scalars, as RowWriter lays them out: x, digits, scales, sums; m, k.</summary>
    internal static readonly string[] XDigitsPointers = ["x", "digits", "scales", "sums"];

    /// <inheritdoc cref="XDigitsPointers"/>
    internal static readonly string[] XDigitsScalars = ["m", "k"];

    /// <summary>The kernel rounding x to int8 digits (see the file's header).</summary>
    internal static GcnKernelSource XDigitsKernel(int digits, int chunk)
    {
        if (digits is < 1 or > 2 || chunk is not (0 or 16 or 32))
        {
            throw new ArgumentOutOfRangeException(nameof(digits), $"{digits} digits with chunk sums of {chunk}: 1 or 2 digits, chunks of 16, 32 or none.");
        }

        var w = new RowWriter(XDigitsName(digits, chunk), arrays: 0);
        var text = new RowText(w);
        var a = w.Arguments(XDigitsPointers, XDigitsScalars);
        string m = a.Scalar("m"), k = a.Scalar("k");
        string blocks = w.S(), kWords = w.S(), chunks = w.S();
        string largest = w.V(), lowest = w.V(), nan = w.V(), radix = w.V();
        w.L($"""
            s_lshr_b32 {blocks}, {k}, 5
            s_lshr_b32 {kWords}, {k}, 2
            v_mov_b32_e32 {largest}, 0x42fe0000
            v_mov_b32_e32 {lowest}, 0xc2fe0000
            v_mov_b32_e32 {nan}, 0x7fc00000
            v_mov_b32_e32 {radix}, 0x437e0000
            """);
        int perBlock = chunk > 0 ? 32 / chunk : 0;
        if (chunk > 0)
        {
            w.L($"s_lshr_b32 {chunks}, {k}, {BitOperations.Log2((uint)chunk)}");
        }

        w.BeginRows(m);
        string xRow = w.Base(a.Pointer("x"), w.RowOffset(k));
        string scaleRow = w.Base(a.Pointer("scales"), w.Product64(w.Row, blocks));
        string? sumRow = chunk > 0 ? w.Base(a.Pointer("sums"), w.Product64(w.Row, chunks)) : null;
        var digitRows = new string[digits];
        for (int d = 0; d < digits; d++)
        {
            // Digit d's row: (d · m + row) · k bytes.
            string index = w.S();
            w.L($"s_mul_i32 {index}, {m}, {d}");
            w.L($"s_add_u32 {index}, {index}, {w.Row}");
            digitRows[d] = w.Base(a.Pointer("digits"), w.Product64(index, kWords));
        }

        // The thread's blocks b = tid, tid + 256, ... of the row: rounds with every lane on, a thread past the row's blocks
        // reading its last (its stores left out).
        string b = w.V(), at = w.V(), round = w.S(), rounds = w.S(), lastBlock = w.S(), valid = w.SPair(), saved = w.SPair();
        string xOffset = w.V(), scaleOffset = w.V(), digitOffset = w.V();
        w.L($"""
            s_add_u32 {rounds}, {blocks}, 0xff
            s_lshr_b32 {rounds}, {rounds}, 8
            s_sub_u32 {lastBlock}, {blocks}, 1
            s_mov_b32 {round}, 0
            v_mov_b32_e32 {b}, {w.Tid}
            """);
        w.Label(".Lblock");
        w.L($"""
            s_cmp_ge_u32 {round}, {rounds}
            s_cbranch_scc1 .Lblocks_done
            v_cmp_gt_u32_e64 {valid}, {blocks}, {b}
            v_min_u32_e32 {at}, {lastBlock}, {b}
            v_lshlrev_b32_e32 {xOffset}, 7, {at}
            """);
        var xs = new string[32];
        for (int q = 0; q < 8; q++)
        {
            int first = text.Range(4);
            w.L($"global_load_dwordx4 %v[{first}:{first + 3}], {xOffset}, {xRow}{BlockOffset(16 * q)}");
            for (int j = 0; j < 4; j++)
            {
                xs[4 * q + j] = string.Create(CultureInfo.InvariantCulture, $"%v{first + j}");
            }
        }

        // The block's largest magnitude, and whether it holds a NaN (v_max_f32 passes over one).
        string most = w.V(), anyNan = w.SPair(), isNan = w.SPair();
        w.L($"v_max_f32_e64 {most}, |{xs[0]}|, |{xs[1]}|");
        for (int i = 2; i < 32; i++)
        {
            w.L($"v_max_f32_e64 {most}, {most}, |{xs[i]}|");
        }

        w.L($"s_mov_b64 {anyNan}, 0");
        for (int i = 0; i < 32; i++)
        {
            w.L($"""
                v_cmp_u_f32_e64 {isNan}, {xs[i]}, {xs[i]}
                s_or_b64 {anyNan}, {anyNan}, {isNan}
                """);
        }

        // The scale (largest / 127) and the inverse (127 / largest), both correctly rounded, 0 for a block of zeros.
        string inverse = w.V(), scale = w.V(), zero = w.SPair();
        RowMath(w, pw => pw.Div(inverse, largest, most));
        RowMath(w, pw => pw.Div(scale, most, largest));
        w.L($"""
            v_cmp_eq_f32_e64 {zero}, 0, {most}
            v_cndmask_b32_e64 {inverse}, {inverse}, 0, {zero}
            v_cndmask_b32_e64 {scale}, {scale}, 0, {zero}
            v_cndmask_b32_e64 {scale}, {scale}, {nan}, {anyNan}
            v_lshlrev_b32_e32 {scaleOffset}, 2, {at}
            """);

        // Each value's digits, four to a word a digit (value j's at byte j mod 4), and each digit's sum over each chunk.
        var words = new int[digits];
        var sums = new string[digits, Math.Max(1, perBlock)];
        for (int d = 0; d < digits; d++)
        {
            words[d] = text.Range(8);
            for (int c = 0; c < perBlock; c++)
            {
                sums[d, c] = w.V();
                w.L($"v_mov_b32_e32 {sums[d, c]}, 0");
            }
        }

        for (int i = 0; i < 32; i++)
        {
            string rest = w.V();
            w.L($"v_mul_f32_e32 {rest}, {xs[i]}, {inverse}");
            for (int d = 0; d < digits; d++)
            {
                string digit = w.V(), integer = w.V(), word = string.Create(CultureInfo.InvariantCulture, $"%v{words[d] + i / 4}");
                w.L($"""
                    v_rndne_f32_e32 {digit}, {rest}
                    v_med3_f32 {digit}, {digit}, {lowest}, {largest}
                    v_cvt_i32_f32_e32 {integer}, {digit}
                    """);
                if (perBlock > 0)
                {
                    w.L($"v_add_u32_e32 {sums[d, i / chunk]}, {sums[d, i / chunk]}, {integer}");
                }

                if (i % 4 == 0)
                {
                    w.L($"v_and_b32_e32 {word}, 0xff, {integer}");
                }
                else if (i % 4 < 3)
                {
                    string low = w.V();
                    w.L($"""
                        v_and_b32_e32 {low}, 0xff, {integer}
                        v_lshl_or_b32 {word}, {low}, {8 * (i % 4)}, {word}
                        """);
                }
                else
                {
                    w.L($"v_lshl_or_b32 {word}, {integer}, 24, {word}");
                }

                if (d + 1 < digits)
                {
                    string next = w.V();
                    w.L($"""
                        v_sub_f32_e32 {next}, {rest}, {digit}
                        v_mul_f32_e32 {next}, {radix}, {next}
                        """);
                    rest = next;
                }
            }
        }

        // The stores, the threads of the row's blocks alone.
        w.L($"""
            v_lshlrev_b32_e32 {digitOffset}, 5, {at}
            s_and_saveexec_b64 {saved}, {valid}
            global_store_dword {scaleOffset}, {scale}, {scaleRow}
            """);
        for (int d = 0; d < digits; d++)
        {
            w.L($"""
                global_store_dwordx4 {digitOffset}, %v[{words[d]}:{words[d] + 3}], {digitRows[d]}
                global_store_dwordx4 {digitOffset}, %v[{words[d] + 4}:{words[d] + 7}], {digitRows[d]} offset:16
                """);
        }

        w.L($"s_mov_b64 exec, {saved}");
        if (sumRow is not null)
        {
            // Each chunk's sum: the last digit's sum joined down, d₁ + d₂ / 254 (the division correctly rounded), every lane
            // on; then stored by the threads of the row's blocks.
            string sumOffset = w.V();
            var joinedSums = new string[perBlock];
            w.L($"v_lshlrev_b32_e32 {sumOffset}, {BitOperations.Log2((uint)(4 * perBlock))}, {at}");
            for (int c = 0; c < perBlock; c++)
            {
                string joined = w.V();
                w.L($"v_cvt_f32_i32_e32 {joined}, {sums[digits - 1, c]}");
                for (int d = digits - 2; d >= 0; d--)
                {
                    string part = w.V(), own = w.V(), sum = w.V();
                    string current = joined;
                    RowMath(w, pw => pw.Div(part, current, radix));
                    w.L($"""
                        v_cvt_f32_i32_e32 {own}, {sums[d, c]}
                        v_add_f32_e32 {sum}, {own}, {part}
                        """);
                    joined = sum;
                }

                joinedSums[c] = joined;
            }

            w.L($"s_and_saveexec_b64 {saved}, {valid}");
            for (int c = 0; c < perBlock; c++)
            {
                w.L($"global_store_dword {sumOffset}, {joinedSums[c]}, {sumRow}{BlockOffset(4 * c)}");
            }

            w.L($"s_mov_b64 exec, {saved}");
        }

        w.L($"""
            v_add_u32_e32 {b}, 0x100, {b}
            s_add_u32 {round}, {round}, 1
            s_branch .Lblock
            """);
        w.Label(".Lblocks_done");
        w.EndRows();
        return w.Source();
    }

    // A global instruction's offset of `bytes` (none for 0).
    private static string BlockOffset(int bytes) => bytes == 0 ? "" : string.Create(CultureInfo.InvariantCulture, $" offset:{bytes}");

    /// <summary>The digits lane's arguments: x's digits, block scales and chunk sums; w, y, the type's tables; m, n, k, the patterns a row of W holds, its bytes.</summary>
    internal static readonly GcnArgument[] DescribedDigitsArguments =
    [
        GcnArgument.Buffer(0, "xd"), GcnArgument.Buffer(8, "xs"), GcnArgument.Buffer(16, "xsum"), GcnArgument.Buffer(24, "w"), GcnArgument.Buffer(32, "y"),
        GcnArgument.Buffer(40, "tables"), GcnArgument.Value(48, 4, "m"), GcnArgument.Value(52, 4, "n"), GcnArgument.Value(56, 4, "k"),
        GcnArgument.Value(60, 4, "units"), GcnArgument.Value(64, 4, "rowbytes"),
    ];

    /// <summary>The name of <paramref name="plan"/>'s digits kernel of <paramref name="rows"/> rows of x and <paramref name="lanes"/> lanes a row of W.</summary>
    internal static string DescribedDigitsName(HipTypePlan plan, int rows, int lanes) =>
        string.Create(CultureInfo.InvariantCulture, $"described_digits_{plan.NamePart}_m{rows}_l{lanes}_d{plan.XDigits}");

    /// <summary>The digits lane's kernel of <paramref name="plan"/> (see the file's header).</summary>
    internal static GcnKernelSource DescribedDigitsKernel(HipTypePlan plan, int rows, int lanes)
    {
        if (!plan.DigitsReadable || !DescribedRows.Contains(rows) || !DescribedLanes.Contains(lanes))
        {
            throw new ArgumentException($"No digits kernel of {rows} rows and {lanes} lanes for this type ({plan.DigitsReason ?? "readable"}).");
        }

        int chunk = plan.DigitsChunk, digits = plan.XDigits;
        bool mins = plan.Mins.Length > 0;
        var w = new ProductWriter(DescribedDigitsName(plan, rows, lanes));
        w.Head(DescribedDigitsArguments, DescribedThreads, lds: 4 * rows * 128 * 4, workgroupIds: 2);
        string m = w.Scalar("m"), n = w.Scalar("n"), k = w.Scalar("k"), units = w.Scalar("units"), rowBytes = w.Scalar("rowbytes");
        string weights = w.Pointer("w"), output = w.Pointer("y"), tables = w.Pointer("tables");

        int perWave = 64 / lanes, shift = BitOperations.Log2((uint)lanes);
        string lane = w.V(), wave = w.S(), t = w.S(), first = w.S(), column = w.V(), part = w.V(), last = w.S(), readRow = w.V();
        w.L($"v_and_b32_e32 {lane}, 63, {w.Tid}");
        w.L($"v_readfirstlane_b32 {t}, {w.Tid}");
        w.L($"s_lshr_b32 {wave}, {t}, 6");
        w.L($"s_mul_i32 {first}, {w.GroupX}, {4 * perWave}");
        w.L($"s_mul_i32 {t}, {wave}, {perWave}");
        w.L($"s_add_u32 {first}, {first}, {t}                       ; the wave's first row of W");
        w.L($"v_lshrrev_b32_e32 {column}, {shift}, {lane}");
        w.L($"v_add_u32_e32 {column}, {first}, {column}               ; the lane's row of W (y's column)");
        w.L($"v_and_b32_e32 {part}, {lanes - 1}, {lane}               ; the lane's place among its row's lanes");
        w.L($"s_sub_u32 {last}, {n}, 1");
        w.L($"v_min_u32_e32 {readRow}, {last}, {column}               ; a row past n reads the last (and is not stored)");

        // Each row of x's digit rows ((d · m + r) · k bytes), block scales (r · k / 32 floats) and chunk sums (r · k / chunk).
        string rg = w.S(), lastX = w.S(), kWords = w.S(), kBlocks = w.S(), kChunks = w.S();
        w.L($"s_mul_i32 {rg}, {w.GroupY}, {rows}");
        w.L($"s_sub_u32 {lastX}, {m}, 1");
        w.L($"s_lshr_b32 {kWords}, {k}, 2");
        w.L($"s_lshr_b32 {kBlocks}, {k}, 5");
        w.L($"s_lshr_b32 {kChunks}, {k}, {BitOperations.Log2((uint)chunk)}");
        var digitRows = new string[digits, rows];
        var scaleRows = new string[rows];
        var sumRows = new string[rows];
        for (int i = 0; i < rows; i++)
        {
            string r = w.S();
            w.L($"s_add_u32 {r}, {rg}, {i}");
            w.L($"s_min_u32 {r}, {r}, {lastX}");
            for (int d = 0; d < digits; d++)
            {
                string index = w.S();
                w.L($"s_mul_i32 {index}, {m}, {d}");
                w.L($"s_add_u32 {index}, {index}, {r}");
                digitRows[d, i] = w.Strided(w.Pointer("xd"), index, kWords);
            }

            scaleRows[i] = w.Strided(w.Pointer("xs"), r, kBlocks);
            if (mins)
            {
                sumRows[i] = w.Strided(w.Pointer("xsum"), r, kChunks);
            }
        }

        string rowOffset = w.V();
        w.L($"v_mul_lo_u32 {rowOffset}, {readRow}, {rowBytes}");
        var tw = new ProductText(w);
        var acc = DigitsProduct(tw, plan, rows, lanes, weights, tables, digitRows, scaleRows, mins ? sumRows : null, rowOffset, units, part, lane, wave);

        // The row's first lane stores its sums, the rows of W below n and of x below m.
        string stores = w.SPair(), inRange = w.SPair(), saved = w.SPair();
        w.L($"v_cmp_eq_u32_e64 {stores}, 0, {part}");
        w.L($"v_cmp_gt_u32_e64 {inRange}, {n}, {column}");
        w.L($"s_and_b64 {stores}, {stores}, {inRange}");
        w.L($"s_and_saveexec_b64 {saved}, {stores}");
        w.L($"s_cbranch_execz .Ldone");
        string columnBytes = w.V();
        w.L($"v_lshlrev_b32_e32 {columnBytes}, 2, {column}");
        for (int i = 0; i < rows; i++)
        {
            string r = w.S(), skip = w.NewLabel();
            w.L($"s_add_u32 {r}, {rg}, {i}");
            w.L($"s_cmp_ge_u32 {r}, {m}");
            w.L($"s_cbranch_scc1 {skip}");
            string yRow = w.Strided(output, r, n);
            w.L($"global_store_dword {columnBytes}, {acc[i]}, {yRow}");
            w.Label(skip);
        }

        w.Label(".Ldone");
        w.L($"s_endpgm");
        return w.Source();
    }

    // The digits lane's body: the lane's sums over its patterns u = part, part + lanes, ... (rounds with every lane of the
    // wave on, a lane past the row's patterns reading its last, its sums left as they are: EXEC narrowed to the valid lanes
    // for the sums' adds alone, as the few-row kernel's), then each row's lane sums by the LDS tree (the row's first lane
    // ends with the row's sum); the sums by row of x.
    private static string[] DigitsProduct(IGcnText w, HipTypePlan plan, int rows, int lanes, string weights, string tables, string[,] digitRows, string[] scaleRows,
        string[]? sumRows, string rowOffset, string units, string part, string lane, string wave)
    {
        int chunk = plan.DigitsChunk, digits = plan.XDigits, words = chunk / 4, shift = BitOperations.Log2((uint)lanes);
        var acc = new string[rows];
        for (int i = 0; i < rows; i++)
        {
            acc[i] = w.V();
            w.L($"v_mov_b32_e32 {acc[i]}, 0");
        }

        string inverseRadix = w.V();
        w.L($"v_mov_b32_e32 {inverseRadix}, {FloatLiteral(1f / 254)}");
        var temps = new Temps(w);
        string lastUnit = w.S(), rounds = w.S(), t = w.S();
        w.L($"s_sub_u32 {lastUnit}, {units}, 1");
        w.L($"s_add_u32 {rounds}, {units}, {lanes - 1}");
        w.L($"s_lshr_b32 {rounds}, {rounds}, {shift}                ; the rounds: the row's patterns over the lanes");

        string u = w.V(), round = w.S(), valid = w.SPair(), whole = w.SPair(), at = w.V(), head = w.NewLabel(), end = w.NewLabel();
        w.L($"s_mov_b32 {round}, 0");
        w.L($"v_mov_b32_e32 {u}, {part}");
        w.Label(head);
        w.L($"s_cmp_ge_u32 {round}, {rounds}");
        w.L($"s_cbranch_scc1 {end}");
        w.L($"v_cmp_gt_u32_e64 {valid}, {units}, {u}                ; a pattern of the row");
        w.L($"v_min_u32_e32 {at}, {lastUnit}, {u}");
        string offset = w.V(), xByte = w.V(), blockByte = w.V(), chunkByte = w.V();
        w.L($"v_mul_u32_u24_e32 {offset}, {Literal(plan.PatternBytes)}, {at}");
        w.L($"v_add_u32_e32 {offset}, {rowOffset}, {offset}             ; the pattern's first byte");
        w.L($"v_mul_u32_u24_e32 {xByte}, {Literal(plan.PatternValues)}, {at}       ; its first value's byte in a digit row");
        w.L($"v_mul_u32_u24_e32 {blockByte}, {Literal(plan.PatternValues / 8)}, {at}    ; its first block's scale (4 bytes a block of 32)");
        if (sumRows is not null)
        {
            w.L($"v_mul_u32_u24_e32 {chunkByte}, {Literal(4 * plan.PatternValues / chunk)}, {at}    ; its first chunk's sum");
        }

        var reader = new UnitReader(w, temps, plan, weights, tables, offset, rowOffset);
        for (int c0 = 0; c0 < plan.PatternValues; c0 += chunk)
        {
            w.Label(w.NewLabel());                                        // a chunk: its loads' registers reused by the next

            // The chunk's codes as int8s, four to a word (value j's at byte j mod 4).
            var codes = new string[words];
            for (int q = 0; q < words; q++)
            {
                string word = temps.Value();
                for (int j = 0; j < 4; j++)
                {
                    string integer = reader.Integer(c0 + 4 * q + j);
                    if (j == 0)
                    {
                        w.L($"v_and_b32_e32 {word}, 0xff, {integer}");
                    }
                    else if (j < 3)
                    {
                        string low = temps.Alu();
                        w.L($"v_and_b32_e32 {low}, 0xff, {integer}");
                        w.L($"v_lshl_or_b32 {word}, {low}, {8 * j}, {word}");
                    }
                    else
                    {
                        w.L($"v_lshl_or_b32 {word}, {integer}, 24, {word}");
                    }
                }

                codes[q] = word;
            }

            string? scale = reader.ScaleProduct(c0), min = reader.MinProduct(c0);
            var joined = new string[rows];
            var xScales = new string[rows];
            var xSums = new string[rows];
            for (int i = 0; i < rows; i++)
            {
                // Each digit's sum of the chunk against its codes, joined s₁ + s₂ / 254.
                var sums = new string[digits];
                for (int d = 0; d < digits; d++)
                {
                    var xWords = new string[words];
                    for (int q4 = 0; q4 < words; q4 += 4)
                    {
                        int first = temps.Quad();
                        string near = Near(w, xByte, c0 + 4 * q4, out int imm);
                        w.L($"global_load_dwordx4 %v[{first}:{first + 3}], {near}, {digitRows[d, i]}{ProductWriter.Offset(imm)}");
                        for (int j = 0; j < 4; j++)
                        {
                            xWords[q4 + j] = string.Create(CultureInfo.InvariantCulture, $"%v{first + j}");
                        }
                    }

                    string sum = temps.Value();
                    w.L($"v_mov_b32_e32 {sum}, 0");
                    for (int q = 0; q < words; q++)
                    {
                        w.L($"v_dot4_i32_i8 {sum}, {codes[q]}, {xWords[q]}, {sum}");
                    }

                    sums[d] = sum;
                }

                joined[i] = temps.Value();
                w.L($"v_cvt_f32_i32_e32 {joined[i]}, {sums[0]}");
                for (int d = 1; d < digits; d++)
                {
                    string next = temps.Alu();
                    w.L($"v_cvt_f32_i32_e32 {next}, {sums[d]}");
                    w.L($"v_fma_f32 {joined[i]}, {next}, {inverseRadix}, {joined[i]}");
                }

                // The chunk's factors at its block's x scale, every lane on (a register written under a narrowed EXEC
                // would be held through the loop, its other lanes kept).
                string xScale = temps.Load();
                string nearScale = Near(w, blockByte, 4 * (c0 / 32), out int scaleImm);
                w.L($"global_load_dword {xScale}, {nearScale}, {scaleRows[i]}{ProductWriter.Offset(scaleImm)}");
                xScales[i] = xScale;
                if (scale is not null)
                {
                    xScales[i] = temps.Alu();
                    w.L($"v_mul_f32_e32 {xScales[i]}, {scale}, {xScale}");
                }

                if (sumRows is not null && min is not null)
                {
                    string xSum = temps.Load(), minFactor = temps.Alu();
                    string nearSum = Near(w, chunkByte, 4 * (c0 / chunk), out int sumImm);
                    w.L($"global_load_dword {xSum}, {nearSum}, {sumRows[i]}{ProductWriter.Offset(sumImm)}");
                    w.L($"v_mul_f32_e32 {minFactor}, {min}, {xScale}");
                    xSums[i] = temps.Alu();
                    w.L($"v_mul_f32_e32 {xSums[i]}, {minFactor}, {xSum}");
                }
            }

            // The sums' adds alone under the valid lanes.
            w.L($"s_and_saveexec_b64 {whole}, {valid}");
            for (int i = 0; i < rows; i++)
            {
                w.L($"v_fma_f32 {acc[i]}, {xScales[i]}, {joined[i]}, {acc[i]}");
                if (min is not null && sumRows is not null)
                {
                    if (plan.MinsAdded)
                    {
                        w.L($"v_add_f32_e32 {acc[i]}, {acc[i]}, {xSums[i]}");
                    }
                    else
                    {
                        w.L($"v_sub_f32_e32 {acc[i]}, {acc[i]}, {xSums[i]}");
                    }
                }
            }

            w.L($"s_mov_b64 exec, {whole}");
        }

        w.L($"v_add_u32_e32 {u}, {lanes}, {u}");
        w.L($"s_add_u32 {round}, {round}, 1");
        w.L($"s_branch {head}");
        w.Label(end);

        // Each row's lane sums by one tree in the wave's LDS: lane l adds lane l + L/2, ..., l + 1.
        string slot = w.V();
        w.L($"s_mul_i32 {t}, {wave}, {Literal(rows * 512)}");
        w.L($"v_lshlrev_b32_e32 {slot}, 2, {lane}");
        w.L($"v_add_u32_e32 {slot}, {t}, {slot}");
        for (int i = 0; i < rows; i++)
        {
            w.L($"ds_write_b32 {slot}, {acc[i]}{ProductWriter.Offset(512 * i)}");
        }

        for (int stride = lanes / 2; stride >= 1; stride /= 2)
        {
            var other = new string[rows];
            for (int i = 0; i < rows; i++)
            {
                other[i] = w.V();
                w.L($"ds_read_b32 {other[i]}, {slot}{ProductWriter.Offset(512 * i + 4 * stride)}");
            }

            for (int i = 0; i < rows; i++)
            {
                w.L($"v_add_f32_e32 {acc[i]}, {acc[i]}, {other[i]}");
                if (stride > 1)
                {
                    w.L($"ds_write_b32 {slot}, {acc[i]}{ProductWriter.Offset(512 * i)}");
                }
            }
        }

        return acc;
    }
}
