// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Gpu.Hip;

// described_tile_g{A}_{key} and described_tile_gn{A}_{key}: a prompt's gate/up pair in one tiled kernel
// (HipBackend.TileGated.cs): hidden [m, n] = act(x · Gᵀ) · (x · Uᵀ) for two weights G and U of one stored type and shape,
// A the activation (0 SiLU, 1 tanh GELU, 2 ReLU, 3 tanh · sigmoid: GatedActivation's kinds). A block of 256 takes 64 rows
// of x by the same output columns of both weights (64 columns; the narrow form, _gn, 32), k in steps of 32, with
// described_tile_p's pipeline (GcnKernels.TilePiped.cs) for both weights:
// - x: the step's 64 rows by 32 values loaded once for both weights, 16 bytes at a time by all 256 work-items;
// - the weights: the step's 32 values of the block's rows of each, the wave's 8 values of its lane's row (the same row and
//   bytes in each weight), every load both need issued before the first is decoded; the narrow form's lanes 0 to 31 keep
//   the gate's values of rows 0 to 31, lanes 32 to 63 the up's (each lane decodes both: a wave's lanes read one pattern
//   place, so a lane's half of the wave picks its weight);
// - the next step's x and values fetched into registers while the step's products wait at the barrier, written to the LDS
//   once the step's products are done: the gate's [kk][column], x's [kk][row], the up's [kk][column]; the narrow form's
//   weights interleaved, [kk][column][gate, up], so a work-item's two columns of both are one 16-byte read.
// Each work-item sums its 4 rows by 4 (narrow: 2) columns of each weight over the step's k in order, the LDS read
// TileGatedReads k a batch (x's 16 bytes, the gate's and the up's 16, the narrow form's both weights' 16, a k), so each
// output's gate and up sums are described_tile's (and described_tile_p's) bit for bit. The epilogue applies the activation
// as GatedActivation does (PointwiseWriter.Gated, the gated_*_f32 kernels' sequence) and writes only act(gate) · up: the
// composition's bits (the two products, then the activation), neither product written to memory. Grid: x = ⌈n / 64⌉ (narrow ⌈n / 32⌉),
// y = ⌈m / 64⌉. LDS: x's step (8 KiB) and each weight's (8 KiB; narrow 4 KiB, the two interleaved).
//
// | Kernel                  | Arguments                                                    | Unit                         | Flops | Bytes        |
// |-------------------------|--------------------------------------------------------------|------------------------------|-------|--------------|
// | described_tile_g(n)A_{key} | x, w0 (gate), w1 (up), hidden, tables; m, n, k, units, rowbytes | an output's k of each weight | 4     | as the type's |
internal static partial class GcnKernels
{
    /// <summary>The fused gate/up tile's arguments: x, the gate's and the up's weights, hidden, the type's tables; m, n, k, the patterns a row holds, its bytes.</summary>
    internal static readonly GcnArgument[] DescribedTileGatedArguments =
    [
        GcnArgument.Buffer(0, "x"), GcnArgument.Buffer(8, "w0"), GcnArgument.Buffer(16, "w1"), GcnArgument.Buffer(24, "hidden"), GcnArgument.Buffer(32, "tables"),
        GcnArgument.Value(40, 4, "m"), GcnArgument.Value(44, 4, "n"), GcnArgument.Value(48, 4, "k"), GcnArgument.Value(52, 4, "units"),
        GcnArgument.Value(56, 4, "rowbytes"),
    ];

    /// <summary>The k a batch of the fused gate/up tiles' LDS reads takes.</summary>
    internal const int TileGatedReads = 2;

    /// <summary>The output columns of each weight a fused gate/up tile's block takes: 64, or 32 in its narrow form.</summary>
    internal static int DescribedTileGatedColumns(bool narrow) => narrow ? DescribedTile / 2 : DescribedTile;

    /// <summary>The LDS a fused gate/up tile declares: a step's 32 values of x's 64 rows and of each weight's columns.</summary>
    internal static int DescribedTileGatedLdsBytes(bool narrow) => 4 * DescribedDepth * (DescribedTile + 2 * DescribedTileGatedColumns(narrow));

    /// <summary>Whether the fused gate/up tiles read <paramref name="plan"/>: the tile's patterns (DescribedTiles), not periodic (the pipelined fetch's reading).</summary>
    internal static bool DescribedTileGates(HipTypePlan plan) => plan.Readable && DescribedTiles(plan) && !plan.Periodic;

    /// <summary>The name of <paramref name="plan"/>'s fused gate/up tile of activation <paramref name="activation"/> (its narrow form with <paramref name="narrow"/>).</summary>
    internal static string DescribedTileGatedName(HipTypePlan plan, int activation, bool narrow = false) =>
        string.Create(CultureInfo.InvariantCulture, $"described_tile_g{(narrow ? "n" : "")}{activation}_{plan.NamePart}");

    /// <summary>
    /// The fused gate/up tile of <paramref name="plan"/> (see the file's header) for activation <paramref name="activation"/>
    /// (0 SiLU, 1 tanh GELU, 2 ReLU, 3 tanh · sigmoid), 64 output columns of each weight a block, or 32 with
    /// <paramref name="narrow"/>.
    /// </summary>
    internal static GcnKernelSource DescribedTileGatedKernel(HipTypePlan plan, int activation, bool narrow = false)
    {
        if (!DescribedTileGates(plan))
        {
            throw new ArgumentException($"No described_tile_g kernel for this type ({plan.Reason ?? $"patterns of {plan.PatternValues} values{(plan.Periodic ? ", periodic" : "")}"}).");
        }

        if (activation is < 0 or > 3)
        {
            throw new ArgumentOutOfRangeException(nameof(activation), activation, "0 to 3.");
        }

        const int Rows = DescribedTile, Depth = DescribedDepth, XBytes = Depth * Rows * 4, PerWave = Depth / 4, Reads = TileGatedReads;
        // A k's row of the weights' LDS (64 values: a weight's 64 columns, or the narrow form's 32 of both interleaved), the
        // weights' area before x's (the narrow form's both), the up's after x's.
        int cols = DescribedTileGatedColumns(narrow), perThread = cols / 16, colBytes = Rows * 4, gateBytes = Depth * colBytes, upAt = gateBytes + XBytes;
        var w = new ProductWriter(DescribedTileGatedName(plan, activation, narrow));
        w.Head(DescribedTileGatedArguments, DescribedThreads, lds: DescribedTileGatedLdsBytes(narrow), workgroupIds: 2);
        string m = w.Scalar("m"), n = w.Scalar("n"), k = w.Scalar("k"), rowBytes = w.Scalar("rowbytes");
        string xBase = w.Pointer("x"), gate = w.Pointer("w0"), up = w.Pointer("w1"), hidden = w.Pointer("hidden"), tables = w.Pointer("tables");
        string row0 = w.S(), col0 = w.S(), wave = w.S(), t = w.S();
        w.L($"s_lshl_b32 {row0}, {w.GroupY}, 6                ; the tile's first row of x and column of hidden");
        w.L($"s_lshl_b32 {col0}, {w.GroupX}, {(narrow ? 5 : 6)}");
        w.L($"v_readfirstlane_b32 {t}, {w.Tid}");
        w.L($"s_lshr_b32 {wave}, {t}, 6");

        // The lane's row of the weights (its column of hidden, clamped into them: the same row and bytes in both) and its
        // first byte; its wave's place in the weights' LDS (kk = 8 · wave + i): [kk][column] the gate's, the up's upAt on;
        // the narrow form's [kk][column][weight], a lane's half of the wave its weight.
        string lane = w.V(), wRow = w.V(), lastW = w.S(), wOffset = w.V(), wSlot = w.V(), waveW = w.S();
        string upper = narrow ? w.SPair() : "";
        w.L($"v_and_b32_e32 {lane}, 63, {w.Tid}");
        w.L($"s_sub_u32 {lastW}, {n}, 1");
        w.L($"s_lshl_b32 {waveW}, {wave}, 11");
        if (narrow)
        {
            string column = w.V(), place = w.V();
            w.L($"""
                v_and_b32_e32 {column}, 31, {lane}
                v_add_u32_e32 {wRow}, {col0}, {column}
                v_cmp_le_u32_e64 {upper}, 32, {lane}                 ; lanes 32 to 63: the up's values
                v_cndmask_b32_e64 {place}, 0, 4, {upper}
                v_lshlrev_b32_e32 {wSlot}, 3, {column}
                v_add_u32_e32 {wSlot}, {place}, {wSlot}
                """);
        }
        else
        {
            w.L($"v_add_u32_e32 {wRow}, {col0}, {lane}");
            w.L($"v_lshlrev_b32_e32 {wSlot}, 2, {lane}");
        }

        w.L($"v_min_u32_e32 {wRow}, {lastW}, {wRow}");
        w.L($"v_mul_lo_u32 {wOffset}, {wRow}, {rowBytes}");
        w.L($"v_add_u32_e32 {wSlot}, {waveW}, {wSlot}                  ; the weights' LDS place of the wave's values");

        // The lane's row of x (rows past m read row m - 1), its two parts' first byte (its wave's 16 bytes and 64 on), and
        // their LDS place ([kk][row], kk = 4 · wave + j and 16 + 4 · wave + j, gateBytes on), as described_tile_p's.
        string xRow = w.V(), lastX = w.S(), xRead = w.V(), xSlot = w.V(), waveX = w.S(), waveSlot = w.S();
        w.L($"s_sub_u32 {lastX}, {m}, 1");
        w.L($"v_add_u32_e32 {xRow}, {row0}, {lane}");
        w.L($"v_min_u32_e32 {xRow}, {lastX}, {xRow}");
        w.L($"v_mul_lo_u32 {xRead}, {xRow}, {k}");
        w.L($"v_lshlrev_b32_e32 {xRead}, 2, {xRead}");
        w.L($"s_lshl_b32 {waveX}, {wave}, 4");
        w.L($"v_add_u32_e32 {xRead}, {waveX}, {xRead}                ; the lane's row, its wave's 16 bytes of a step");
        w.L($"s_lshl_b32 {waveSlot}, {wave}, 10");
        w.L($"s_add_u32 {waveSlot}, {waveSlot}, {Literal(gateBytes)}");
        w.L($"v_lshlrev_b32_e32 {xSlot}, 2, {lane}");
        w.L($"v_add_u32_e32 {xSlot}, {waveSlot}, {xSlot}                 ; x's LDS place of the lane's parts");

        int outputs = 4 * perThread;
        string[] gateSums = new string[outputs], upSums = new string[outputs];
        for (int i = 0; i < outputs; i++)
        {
            (gateSums[i], upSums[i]) = (w.V(), w.V());
            w.L($"v_mov_b32_e32 {gateSums[i]}, 0");
            w.L($"v_mov_b32_e32 {upSums[i]}, 0");
        }

        string tx = w.V(), ty = w.V(), aRead = w.V(), bRead = w.V();
        w.L($"v_and_b32_e32 {tx}, 15, {w.Tid}               ; this thread's columns (tx) and four rows (ty)");
        w.L($"v_lshrrev_b32_e32 {ty}, 4, {w.Tid}");
        w.L($"v_lshlrev_b32_e32 {aRead}, 4, {ty}");
        w.L($"v_lshlrev_b32_e32 {bRead}, 4, {tx}");

        // The step fetched into registers: x's two parts, the wave's 8 values of each weight (the narrow form: of its lane's weight).
        int xa = w.Range(4), xb = w.Range(4);
        var gateValues = new string[PerWave];
        var upValues = new string[PerWave];
        var held = new string[PerWave];
        for (int i = 0; i < PerWave; i++)
        {
            (gateValues[i], upValues[i]) = (w.V(), w.V());
            held[i] = narrow ? w.V() : "";
        }

        // The step's pattern and chunk (as described_tile walks them), and whether a step was fetched before.
        int chunks = Math.Max(1, plan.PatternValues / Depth);
        string k0 = w.S(), chunk = w.S(), unit = w.S(), one = w.S(), started = w.S(), k0Bytes = w.S();
        w.L($"s_mov_b32 {k0}, 0");
        w.L($"s_mov_b32 {unit}, 0                                    ; the step's (first) pattern of the row");
        w.L($"s_mov_b32 {chunk}, 0                                   ; and its chunk of 32 values");
        w.L($"s_mov_b32 {started}, 0");
        w.L($"s_branch .Lfetch");

        // The step's x and the weights' values from the registers into the LDS, then every product waits for them.
        w.Label(".Lstep");
        for (int j = 0; j < 4; j++)
        {
            w.L($"ds_write_b32 {xSlot}, %v{xa + j}{ProductWriter.Offset(j * Rows * 4)}");
            w.L($"ds_write_b32 {xSlot}, %v{xb + j}{ProductWriter.Offset((16 + j) * Rows * 4)}");
        }

        for (int i = 0; i < PerWave; i++)
        {
            if (narrow)
            {
                w.L($"ds_write_b32 {wSlot}, {held[i]}{ProductWriter.Offset(i * colBytes)}");
                continue;
            }

            w.L($"ds_write_b32 {wSlot}, {gateValues[i]}{ProductWriter.Offset(i * colBytes)}");
            w.L($"ds_write_b32 {wSlot}, {upValues[i]}{ProductWriter.Offset(upAt + i * colBytes)}");
        }

        w.L($"s_barrier");
        w.L($"s_add_u32 {k0}, {k0}, {Depth}");
        if (chunks > 1)
        {
            // The next chunk; past the pattern's last, the next pattern's first.
            w.L($"s_add_u32 {chunk}, {chunk}, 1");
            w.L($"s_cmp_eq_u32 {chunk}, {chunks}");
            w.L($"s_cselect_b32 {chunk}, 0, {chunk}");
            w.L($"s_cselect_b32 {one}, 1, 0");
            w.L($"s_add_u32 {unit}, {unit}, {one}");
        }
        else
        {
            w.L($"s_add_u32 {unit}, {unit}, {Math.Max(1, Depth / plan.PatternValues)}");
        }

        w.L($"s_cmp_ge_u32 {k0}, {k}");
        w.L($"s_cbranch_scc1 .Lcompute");

        // The next step's x (two 16-byte loads) and the weights' values (the wave's 8 of each), into the registers.
        w.Label(".Lfetch");
        string xAt = w.V();
        w.L($"s_lshl_b32 {k0Bytes}, {k0}, 2");
        w.L($"v_add_u32_e32 {xAt}, {k0Bytes}, {xRead}");
        w.L($"global_load_dwordx4 %v[{xa}:{xa + 3}], {xAt}, {xBase}");
        w.L($"global_load_dwordx4 %v[{xb}:{xb + 3}], {xAt}, {xBase} offset:64");
        FetchPair(w, plan, chunks, chunk, unit, wave, wOffset, gate, up, tables, gateValues, upValues);
        for (int i = 0; narrow && i < PerWave; i++)
        {
            w.L($"v_cndmask_b32_e64 {held[i]}, {gateValues[i]}, {upValues[i]}, {upper}");
        }

        w.L($"s_cmp_eq_u32 {started}, 0");
        w.L($"s_mov_b32 {started}, 1");
        w.L($"s_cbranch_scc1 .Lstep                                  ; the first step: nothing in the LDS yet");

        // Every thread: its outputs of each weight over the step's 32 values, in k's order (described_tile's sums), the LDS
        // read Reads k a batch: x's 16 bytes, the gate's and the up's 16 (narrow: both weights' two columns, 16).
        w.Label(".Lcompute");
        for (int group = 0; group < Depth / Reads; group++)
        {
            w.Label(string.Create(CultureInfo.InvariantCulture, $".Lk{group}"));
            int[] ra = new int[Reads], rg = new int[Reads], ru = new int[Reads];
            for (int q = 0; q < Reads; q++)
            {
                int kk = Reads * group + q;
                (ra[q], rg[q]) = (w.Range(4), w.Range(4));
                w.L($"ds_read_b128 %v[{ra[q]}:{ra[q] + 3}], {aRead}{ProductWriter.Offset(gateBytes + Rows * 4 * kk)}");
                w.L($"ds_read_b128 %v[{rg[q]}:{rg[q] + 3}], {bRead}{ProductWriter.Offset(colBytes * kk)}");
                if (!narrow)
                {
                    ru[q] = w.Range(4);
                    w.L($"ds_read_b128 %v[{ru[q]}:{ru[q] + 3}], {bRead}{ProductWriter.Offset(upAt + colBytes * kk)}");
                }
            }

            for (int q = 0; q < Reads; q++)
            {
                for (int i = 0; i < 4; i++)
                {
                    for (int j = 0; j < perThread; j++)
                    {
                        // The narrow form's column j of each weight: its pair's gate then up (the read's 2j and 2j + 1).
                        int gateAt = narrow ? rg[q] + 2 * j : rg[q] + j, upAt2 = narrow ? rg[q] + 2 * j + 1 : ru[q] + j;
                        w.L($"v_fma_f32 {gateSums[perThread * i + j]}, %v{ra[q] + i}, %v{gateAt}, {gateSums[perThread * i + j]}");
                        w.L($"v_fma_f32 {upSums[perThread * i + j]}, %v{ra[q] + i}, %v{upAt2}, {upSums[perThread * i + j]}");
                    }
                }
            }
        }

        w.L($"s_barrier");
        w.L($"s_cmp_ge_u32 {k0}, {k}");
        w.L($"s_cbranch_scc1 .Lstore");
        w.L($"s_branch .Lstep");

        // The outputs within m and n: act(gate) · up as GatedActivation computes it, hidden alone written.
        w.Label(".Lstore");
        var activationText = new System.Text.StringBuilder();
        var (g, u, h) = GatedText(w, activation, activationText);
        string rowsOut = w.V(), colsOut = w.V(), mask = w.SPair(), inside = w.SPair(), savedS = w.SPair(), address = w.V();
        w.L($"v_lshlrev_b32_e32 {rowsOut}, 2, {ty}");
        w.L($"v_add_u32_e32 {rowsOut}, {row0}, {rowsOut}");
        w.L($"v_lshlrev_b32_e32 {colsOut}, {(narrow ? 1 : 2)}, {tx}");
        w.L($"v_add_u32_e32 {colsOut}, {col0}, {colsOut}");
        for (int i = 0; i < 4; i++)
        {
            for (int j = 0; j < perThread; j++)
            {
                string r = w.V(), c2 = w.V();
                w.L($"v_mov_b32_e32 {g}, {gateSums[perThread * i + j]}");
                w.L($"v_mov_b32_e32 {u}, {upSums[perThread * i + j]}");
                w.Lines(activationText);
                w.L($"v_add_u32_e32 {r}, {i}, {rowsOut}");
                w.L($"v_add_u32_e32 {c2}, {j}, {colsOut}");
                w.L($"v_cmp_gt_u32_e64 {mask}, {m}, {r}");
                w.L($"v_cmp_gt_u32_e64 {inside}, {n}, {c2}");
                w.L($"s_and_b64 {mask}, {mask}, {inside}");
                w.L($"s_and_saveexec_b64 {savedS}, {mask}");
                w.L($"v_mul_lo_u32 {address}, {r}, {n}");
                w.L($"v_add_u32_e32 {address}, {address}, {c2}");
                w.L($"v_lshlrev_b32_e32 {address}, 2, {address}");
                w.L($"global_store_dword {address}, {h}, {hidden}");
                w.L($"s_or_b64 exec, exec, {savedS}");
            }
        }

        w.L($"s_endpgm");
        return w.Source();
    }

    // The wave's 8 values of the step's 32 of its lane's row of each weight into `gateValues` and `upValues` (FetchW's
    // reading for two weights of one type: the same row and bytes in each): a branch for each chunk of a pattern and each
    // wave (both uniform), every load of both weights' values issued first (UnitReader.Preload), then each decoded.
    private static void FetchPair(ProductWriter w, HipTypePlan plan, int chunks, string chunk, string unit, string wave, string wOffset, string gate, string up,
        string tables, string[] gateValues, string[] upValues)
    {
        const int Depth = DescribedDepth, PerWave = Depth / 4;
        var text = new ProductText(w);
        var temps = new Temps(text);
        string unitBytes = w.S(), offset = w.V(), done = w.NewLabel();
        w.L($"s_mul_i32 {unitBytes}, {unit}, {Literal(plan.PatternBytes)}");
        w.L($"v_add_u32_e32 {offset}, {unitBytes}, {wOffset}            ; the step's first pattern's first byte");
        for (int c = 0; c < chunks; c++)
        {
            string nextChunk = w.NewLabel();
            if (chunks > 1 && c < chunks - 1)
            {
                w.L($"s_cmp_eq_u32 {chunk}, {c}");
                w.L($"s_cbranch_scc0 {nextChunk}");
            }

            for (int wv = 0; wv < 4; wv++)
            {
                string nextWave = w.NewLabel();
                if (wv < 3)
                {
                    w.L($"s_cmp_eq_u32 {wave}, {wv}");
                    w.L($"s_cbranch_scc0 {nextWave}");
                }

                // The wave's values: the step's values 8 · wave to 8 · wave + 7, of the chunk's pattern (or of the patterns a
                // step takes), of each weight.
                int patterns = Math.Max(1, Depth / plan.PatternValues);
                var gateReaders = new UnitReader?[patterns];
                var upReaders = new UnitReader?[patterns];
                var places = new (int Pattern, int Value)[PerWave];
                for (int i = 0; i < PerWave; i++)
                {
                    int step = PerWave * wv + i, pattern = chunks > 1 ? 0 : step / plan.PatternValues, v = chunks > 1 ? c * Depth + step : step % plan.PatternValues;
                    if (gateReaders[pattern] is null)
                    {
                        string at = offset;
                        if (pattern > 0)
                        {
                            at = w.V();
                            w.L($"v_add_u32_e32 {at}, {Literal(pattern * plan.PatternBytes)}, {offset}");
                        }

                        gateReaders[pattern] = new UnitReader(text, temps, plan, gate, tables, at, wOffset);
                        upReaders[pattern] = new UnitReader(text, temps, plan, up, tables, at, wOffset);
                    }

                    places[i] = (pattern, v);
                }

                foreach (var (pattern, v) in places)
                {
                    gateReaders[pattern]!.Preload(v);
                    upReaders[pattern]!.Preload(v);
                }

                for (int i = 0; i < PerWave; i++)
                {
                    w.L($"v_mov_b32_e32 {gateValues[i]}, {gateReaders[places[i].Pattern]!.Value(places[i].Value)}");
                }

                for (int i = 0; i < PerWave; i++)
                {
                    w.L($"v_mov_b32_e32 {upValues[i]}, {upReaders[places[i].Pattern]!.Value(places[i].Value)}");
                }

                w.L($"s_branch {done}");
                w.Label(nextWave);
            }

            if (chunks > 1 && c < chunks - 1)
            {
                w.Label(nextChunk);
            }
        }

        w.Label(done);
    }
}
