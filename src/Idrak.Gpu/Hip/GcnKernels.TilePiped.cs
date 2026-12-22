// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Gpu.Hip;

// described_tile_p_{key}: the tiled stored product (described_tile's 64 rows of x by 64 rows of W a block of 256, k in steps
// of 32, every work-item's 4 × 4 outputs summed over k in order from the same LDS layout, so its outputs are described_tile's
// bit for bit) with its loads pipelined, a candidate beside it:
// - x: the step's 64 rows by 32 values loaded 16 bytes at a time by all 256 work-items, each its row (its lane) and two of
//   the row's eight 16-byte parts (its wave's and four on), both loads issued before any LDS write;
// - W: the step's 32 values of the block's 64 rows decoded by the four waves, each its 8 values of its lane's row, every
//   load they need issued before the first of them is decoded (UnitReader.Preload; a pattern not on whole words, the
//   physical words its words join), so a step waits for its words once;
// - the next step's x and W fetched into registers (its loads and decode) while the step's products wait at the barrier
//   for the LDS, then written to the LDS once the step's products are done: one memory latency a step, overlapped.
// The products read the LDS a batch of k at a time, each work-item's 4 × 4 outputs summed over the batch's k in order:
// described_tile_p 4 k a batch (described_tile's batches), described_tile_p2 2 k a batch, so the batch's reads take 16
// registers, not 32, beside the next step's x and W the pipeline holds (its outputs the same bits: every output's sums in
// k's order either way).
internal static partial class GcnKernels
{
    /// <summary>The k a batch of the pipelined tiles' LDS reads takes: described_tile_p's and described_tile_p2's.</summary>
    internal const int TilePipedReads = 4, TilePiped2Reads = 2;

    /// <summary>The name of <paramref name="plan"/>'s pipelined tiled kernel reading the LDS <paramref name="reads"/> k a batch.</summary>
    internal static string DescribedTilePipedName(HipTypePlan plan, int reads = TilePipedReads) =>
        string.Create(CultureInfo.InvariantCulture, $"described_tile_p{(reads == TilePipedReads ? "" : "2")}_{plan.NamePart}");

    /// <summary>
    /// The pipelined tiled kernel of <paramref name="plan"/> (see the file's header), its products reading the LDS
    /// <paramref name="reads"/> k a batch (<see cref="TilePipedReads"/> or <see cref="TilePiped2Reads"/>).
    /// </summary>
    internal static GcnKernelSource DescribedTilePipedKernel(HipTypePlan plan, int reads = TilePipedReads)
    {
        if (!plan.Readable || !DescribedTiles(plan))
        {
            throw new ArgumentException($"No described_tile_p kernel for this type ({plan.Reason ?? $"patterns of {plan.PatternValues} values"}).");
        }

        if (reads is not (TilePipedReads or TilePiped2Reads))
        {
            throw new ArgumentOutOfRangeException(nameof(reads), reads, $"The pipelined tiles read the LDS {TilePipedReads} or {TilePiped2Reads} k a batch.");
        }

        const int Tile = DescribedTile, Depth = DescribedDepth, WBytes = Depth * Tile * 4, PerWave = Depth / 4;
        var w = new ProductWriter(DescribedTilePipedName(plan, reads));
        w.Head(DescribedArguments, DescribedThreads, lds: 2 * WBytes, workgroupIds: 2);
        string m = w.Scalar("m"), n = w.Scalar("n"), k = w.Scalar("k"), rowBytes = w.Scalar("rowbytes");
        string xBase = w.Pointer("x"), weights = w.Pointer("w"), yBase = w.Pointer("y"), tables = w.Pointer("tables");
        string row0 = w.S(), col0 = w.S(), wave = w.S(), t = w.S();
        w.L($"s_lshl_b32 {row0}, {w.GroupY}, 6                ; the tile's first row of x and of W");
        w.L($"s_lshl_b32 {col0}, {w.GroupX}, 6");
        w.L($"v_readfirstlane_b32 {t}, {w.Tid}");
        w.L($"s_lshr_b32 {wave}, {t}, 6");

        // The lane's row of W (clamped into W) and its first byte; its wave's place in W's LDS ([kk][row], kk = 8 · wave + i).
        string lane = w.V(), wRow = w.V(), lastW = w.S(), wOffset = w.V(), wSlot = w.V(), waveW = w.S();
        w.L($"v_and_b32_e32 {lane}, 63, {w.Tid}");
        w.L($"s_sub_u32 {lastW}, {n}, 1");
        w.L($"v_add_u32_e32 {wRow}, {col0}, {lane}");
        w.L($"v_min_u32_e32 {wRow}, {lastW}, {wRow}");
        w.L($"v_mul_lo_u32 {wOffset}, {wRow}, {rowBytes}");
        w.L($"s_lshl_b32 {waveW}, {wave}, 11");
        w.L($"v_lshlrev_b32_e32 {wSlot}, 2, {lane}");
        w.L($"v_add_u32_e32 {wSlot}, {waveW}, {wSlot}                  ; W's LDS place of the wave's values");

        // The lane's row of x (rows past m read row m - 1), its two parts' first byte (its wave's 16 bytes and 64 on), and
        // their LDS place ([kk][row], kk = 4 · wave + j and 16 + 4 · wave + j).
        string xRow = w.V(), lastX = w.S(), xRead = w.V(), xSlot = w.V(), waveX = w.S(), waveSlot = w.S();
        w.L($"s_sub_u32 {lastX}, {m}, 1");
        w.L($"v_add_u32_e32 {xRow}, {row0}, {lane}");
        w.L($"v_min_u32_e32 {xRow}, {lastX}, {xRow}");
        w.L($"v_mul_lo_u32 {xRead}, {xRow}, {k}");
        w.L($"v_lshlrev_b32_e32 {xRead}, 2, {xRead}");
        w.L($"s_lshl_b32 {waveX}, {wave}, 4");
        w.L($"v_add_u32_e32 {xRead}, {waveX}, {xRead}                ; the lane's row, its wave's 16 bytes of a step");
        w.L($"s_lshl_b32 {waveSlot}, {wave}, 10");
        w.L($"s_add_u32 {waveSlot}, {waveSlot}, {Literal(WBytes)}");
        w.L($"v_lshlrev_b32_e32 {xSlot}, 2, {lane}");
        w.L($"v_add_u32_e32 {xSlot}, {waveSlot}, {xSlot}                 ; x's LDS place of the lane's parts");

        string[] acc = new string[16];
        for (int i = 0; i < acc.Length; i++)
        {
            acc[i] = w.V();
            w.L($"v_mov_b32_e32 {acc[i]}, 0");
        }

        string tx = w.V(), ty = w.V(), aRead = w.V(), bRead = w.V();
        w.L($"v_and_b32_e32 {tx}, 15, {w.Tid}               ; this thread's four columns (tx) and four rows (ty)");
        w.L($"v_lshrrev_b32_e32 {ty}, 4, {w.Tid}");
        w.L($"v_lshlrev_b32_e32 {aRead}, 4, {ty}");
        w.L($"v_lshlrev_b32_e32 {bRead}, 4, {tx}");

        // The step fetched into registers: x's two parts, the wave's 8 values of W.
        int xa = w.Range(4), xb = w.Range(4);
        var wv = new string[PerWave];
        for (int i = 0; i < PerWave; i++)
        {
            wv[i] = w.V();
        }

        // The step's pattern and chunk (as described_tile walks them), and whether a step was fetched before.
        int chunks = Math.Max(1, plan.PatternValues / Depth);
        string k0 = w.S(), chunk = w.S(), unit = w.S(), one = w.S(), started = w.S(), k0Bytes = w.S();
        w.L($"s_mov_b32 {k0}, 0");
        w.L($"s_mov_b32 {unit}, 0                                    ; the step's (first) pattern of the row");
        w.L($"s_mov_b32 {chunk}, 0                                   ; and its chunk of 32 values");
        w.L($"s_mov_b32 {started}, 0");
        w.L($"s_branch .Lfetch");

        // The step's x and W from the registers into the LDS, then every product waits for them.
        w.Label(".Lstep");
        for (int j = 0; j < 4; j++)
        {
            w.L($"ds_write_b32 {xSlot}, %v{xa + j}{ProductWriter.Offset(j * Tile * 4)}");
            w.L($"ds_write_b32 {xSlot}, %v{xb + j}{ProductWriter.Offset((16 + j) * Tile * 4)}");
        }

        for (int i = 0; i < PerWave; i++)
        {
            w.L($"ds_write_b32 {wSlot}, {wv[i]}{ProductWriter.Offset(i * Tile * 4)}");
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

        // The next step's x (two 16-byte loads) and W (the wave's 8 values: its chunk's, its wave's, decoded after every
        // load they need is issued), into the registers.
        w.Label(".Lfetch");
        string xAt = w.V();
        w.L($"s_lshl_b32 {k0Bytes}, {k0}, 2");
        w.L($"v_add_u32_e32 {xAt}, {k0Bytes}, {xRead}");
        w.L($"global_load_dwordx4 %v[{xa}:{xa + 3}], {xAt}, {xBase}");
        w.L($"global_load_dwordx4 %v[{xb}:{xb + 3}], {xAt}, {xBase} offset:64");
        FetchW(w, plan, chunks, chunk, unit, wave, wOffset, weights, tables, wv);
        w.L($"s_cmp_eq_u32 {started}, 0");
        w.L($"s_mov_b32 {started}, 1");
        w.L($"s_cbranch_scc1 .Lstep                                  ; the first step: nothing in the LDS yet");

        // Every thread: its 4 × 4 outputs' products of the step's 32 values, in k's order (described_tile's), the LDS read
        // `reads` k a batch.
        w.Label(".Lcompute");
        for (int group = 0; group < Depth / reads; group++)
        {
            w.Label(string.Create(CultureInfo.InvariantCulture, $".Lk{group}"));
            int[] ra = new int[reads], rb = new int[reads];
            for (int q = 0; q < reads; q++)
            {
                int kk = reads * group + q;
                ra[q] = w.Range(4);
                rb[q] = w.Range(4);
                w.L($"ds_read_b128 %v[{ra[q]}:{ra[q] + 3}], {aRead}{ProductWriter.Offset(WBytes + Tile * 4 * kk)}");
                w.L($"ds_read_b128 %v[{rb[q]}:{rb[q] + 3}], {bRead}{ProductWriter.Offset(Tile * 4 * kk)}");
            }

            for (int q = 0; q < reads; q++)
            {
                for (int i = 0; i < 4; i++)
                {
                    for (int j = 0; j < 4; j++)
                    {
                        w.L($"v_fma_f32 {acc[4 * i + j]}, %v{ra[q] + i}, %v{rb[q] + j}, {acc[4 * i + j]}");
                    }
                }
            }
        }

        w.L($"s_barrier");
        w.L($"s_cmp_ge_u32 {k0}, {k}");
        w.L($"s_cbranch_scc1 .Lstore");
        w.L($"s_branch .Lstep");

        // The outputs within m and n.
        w.Label(".Lstore");
        string rowsOut = w.V(), colsOut = w.V(), mask = w.SPair(), inside = w.SPair(), savedS = w.SPair(), address = w.V();
        w.L($"v_lshlrev_b32_e32 {rowsOut}, 2, {ty}");
        w.L($"v_add_u32_e32 {rowsOut}, {row0}, {rowsOut}");
        w.L($"v_lshlrev_b32_e32 {colsOut}, 2, {tx}");
        w.L($"v_add_u32_e32 {colsOut}, {col0}, {colsOut}");
        for (int i = 0; i < 4; i++)
        {
            for (int j = 0; j < 4; j++)
            {
                string r = w.V(), c2 = w.V();
                w.L($"v_add_u32_e32 {r}, {i}, {rowsOut}");
                w.L($"v_add_u32_e32 {c2}, {j}, {colsOut}");
                w.L($"v_cmp_gt_u32_e64 {mask}, {m}, {r}");
                w.L($"v_cmp_gt_u32_e64 {inside}, {n}, {c2}");
                w.L($"s_and_b64 {mask}, {mask}, {inside}");
                w.L($"s_and_saveexec_b64 {savedS}, {mask}");
                w.L($"v_mul_lo_u32 {address}, {r}, {n}");
                w.L($"v_add_u32_e32 {address}, {address}, {c2}");
                w.L($"v_lshlrev_b32_e32 {address}, 2, {address}");
                w.L($"global_store_dword {address}, {acc[4 * i + j]}, {yBase}");
                w.L($"s_or_b64 exec, exec, {savedS}");
            }
        }

        w.L($"s_endpgm");
        return w.Source();
    }

    // The wave's 8 values of the step's 32 of its lane's row of W into `wv`: a branch for each chunk of a pattern and each
    // wave (both uniform), its values' loads issued first (UnitReader.Preload), then each decoded.
    private static void FetchW(ProductWriter w, HipTypePlan plan, int chunks, string chunk, string unit, string wave, string wOffset, string weights, string tables,
        string[] wv)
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

            for (int g = 0; g < 4; g++)
            {
                string nextWave = w.NewLabel();
                if (g < 3)
                {
                    w.L($"s_cmp_eq_u32 {wave}, {g}");
                    w.L($"s_cbranch_scc0 {nextWave}");
                }

                // The wave's values: the step's values 8g to 8g + 7, of the chunk's pattern (or of the patterns a step takes).
                var readers = new UnitReader?[Math.Max(1, Depth / plan.PatternValues)];
                var places = new (UnitReader Reader, int Value)[PerWave];
                for (int i = 0; i < PerWave; i++)
                {
                    int step = PerWave * g + i, pattern = chunks > 1 ? 0 : step / plan.PatternValues, v = chunks > 1 ? c * Depth + step : step % plan.PatternValues;
                    if (readers[pattern] is not { } reader)
                    {
                        string at = offset;
                        if (pattern > 0)
                        {
                            at = w.V();
                            w.L($"v_add_u32_e32 {at}, {Literal(pattern * plan.PatternBytes)}, {offset}");
                        }

                        reader = readers[pattern] = new UnitReader(text, temps, plan, weights, tables, at, wOffset);
                    }

                    places[i] = (reader, v);
                }

                foreach (var (reader, v) in places)
                {
                    reader.Preload(v);
                }

                for (int i = 0; i < PerWave; i++)
                {
                    w.L($"v_mov_b32_e32 {wv[i]}, {places[i].Reader.Value(places[i].Value)}");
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
