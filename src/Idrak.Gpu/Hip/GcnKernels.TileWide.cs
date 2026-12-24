// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Gpu.Hip;

// described_tile_pw_{key} and described_tile_pw4_{key}: the prompt's tiled stored product (described_tile_p's pipeline,
// GcnKernels.TilePiped.cs) with a wider register micro-tile, so the LDS is read less a product. described_tile_p's
// work-item keeps 4 × 4 outputs and reads 32 bytes of the LDS for its 16 products a k (0.5 a byte): at a gfx9 compute
// unit's full rate of products that is all its LDS returns. Here a work-item keeps 8 rows of x by 8 rows of W
// (described_tile_pw: a block of 128 × 128, 64 bytes for 64 products a k, 1 a byte) or 8 by 4 (described_tile_pw4: 128
// rows of x by 64 of W, 48 bytes for 32 products, 0.67 a byte, half the sums' registers). The block's 128 rows of x also
// take each decoded value of W twice as far (W's decode a product half described_tile_p's), and pw's 128 rows of W each
// loaded value of x twice as far.
// - x: the step's 128 rows by 32 values loaded by all 256 work-items, each the rows lane and lane + 64, its wave's 16 bytes
//   of each and 64 on (both loads of each row issued before any LDS write);
// - W: the step's 32 values of the block's rows decoded by the four waves, every load a wave's values need issued before the
//   first is decoded (UnitReader.Preload): pw4's wave g its 8 values 8g to 8g + 7 of row lane (described_tile_p's), pw's 16
//   values 16 · (g / 2) to 16 · (g / 2) + 15 of row lane + 64 · (g mod 2) (two branches of the fetch a chunk, not four: its
//   code within the branches' reach);
// - the next step's x and W fetched into registers while the step's products wait at the barrier, written to the LDS
//   ([kk][row]: W's, then x's) once the step's products are done.
// Each work-item's rows are 4ty to 4ty + 3 and 64 on, its rows of W 4tx to 4tx + 3 (and, pw, 64 on), so each 16-byte LDS
// read of a wave is described_tile_p's (16 bytes apart: no bank taken twice); the reads of k + 1 issued before the
// products of k. Each work-item adds its outputs' products over k in order, so each output's sum is described_tile's (and
// described_tile_p's) bit for bit. Grid: x = ⌈n / rows of W⌉, y = ⌈m / 128⌉.
// The late forms (described_tile_pwl, described_tile_pwl4: `late`, a pattern on whole words, not periodic) decode W after
// the step's products: the fetch only issues the next step's loads of W (the words each of the wave's values reads, as its
// reader would load them: a 16-byte run where the pattern is whole runs, else a word) into one set of registers every
// branch of the fetch shares, the step's products run while they are in flight, and the next step's start decodes them
// (the same reader's instructions on the same words) and writes them to the LDS. Without it the decode follows the loads
// at once, and the wave waits there for them (and, vmcnt retiring in order, for x's issued before them) before its
// products. The same bits: only where the decode runs moves.
internal static partial class GcnKernels
{
    /// <summary>Rows of x a wide tile's block takes, and the rows of W of its two forms (described_tile_pw, described_tile_pw4).</summary>
    internal const int DescribedTileWideRows = 128;

    /// <summary>The rows of W a wide tile's block takes: 128 (described_tile_pw), or 64 (<paramref name="narrow"/>: described_tile_pw4).</summary>
    internal static int DescribedTileWideColumns(bool narrow) => narrow ? 64 : 128;

    /// <summary>The LDS a wide tile declares: a step's 32 values of its rows of W and of its 128 rows of x.</summary>
    internal static int DescribedTileWideLdsBytes(bool narrow) => 4 * DescribedDepth * (DescribedTileWideRows + DescribedTileWideColumns(narrow));

    /// <summary>The name of <paramref name="plan"/>'s wide tile (<paramref name="narrow"/>: its 8 × 4 form; <paramref name="late"/>: its late decode's).</summary>
    internal static string DescribedTileWideName(HipTypePlan plan, bool narrow = false, bool late = false) =>
        string.Create(CultureInfo.InvariantCulture, $"described_tile_pw{(late ? "l" : "")}{(narrow ? "4" : "")}_{plan.NamePart}");

    /// <summary>Whether the wide tiles read <paramref name="plan"/>: the tile's patterns, not periodic (the pipelined fetch's reading, described_tile_p's).</summary>
    internal static bool DescribedTileWides(HipTypePlan plan) => plan.Readable && DescribedTiles(plan) && !plan.Periodic;

    /// <summary>Whether the wide tiles' late forms read <paramref name="plan"/>: the wide tiles' plans whose patterns are whole words (the words loaded before the reader).</summary>
    internal static bool DescribedTileWideLates(HipTypePlan plan) => DescribedTileWides(plan) && plan.WordPatterns;

    /// <summary>
    /// The wide tile of <paramref name="plan"/> (see the file's header): 8 × 8 outputs a work-item over a block of 128 × 128,
    /// or with <paramref name="narrow"/> 8 × 4 over 128 rows of x by 64 of W; with <paramref name="late"/>, W decoded after
    /// the step's products (its loads in flight under them).
    /// </summary>
    internal static GcnKernelSource DescribedTileWideKernel(HipTypePlan plan, bool narrow = false, bool late = false)
    {
        if (!DescribedTileWides(plan) || late && !DescribedTileWideLates(plan))
        {
            throw new ArgumentException($"No described_tile_pw{(late ? "l" : "")} kernel for this type ({plan.Reason ?? $"patterns of {plan.PatternValues} values in {plan.PatternBytes} bytes{(plan.Periodic ? ", periodic" : "")}"}).");
        }

        const int XRows = DescribedTileWideRows, Depth = DescribedDepth, RowsAThread = 8;
        int wRows = DescribedTileWideColumns(narrow), colsAThread = wRows / 16, wSets = wRows / 64, xSets = XRows / 64;
        int perWave = Depth * wSets / 4, groups = 4 / wSets;                 // a wave's values of W a step, and the waves' groups of values
        int wBytes = Depth * wRows * 4, xRowBytes = XRows * 4, wRowBytes = wRows * 4;
        var w = new ProductWriter(DescribedTileWideName(plan, narrow, late));
        w.Head(DescribedArguments, DescribedThreads, lds: DescribedTileWideLdsBytes(narrow), workgroupIds: 2);
        string m = w.Scalar("m"), n = w.Scalar("n"), k = w.Scalar("k"), rowBytes = w.Scalar("rowbytes");
        string xBase = w.Pointer("x"), weights = w.Pointer("w"), yBase = w.Pointer("y"), tables = w.Pointer("tables");
        string row0 = w.S(), col0 = w.S(), wave = w.S(), t = w.S();
        w.L($"s_lshl_b32 {row0}, {w.GroupY}, 7                ; the tile's first row of x");
        w.L($"s_lshl_b32 {col0}, {w.GroupX}, {(narrow ? 6 : 7)}                ; and of W");
        w.L($"v_readfirstlane_b32 {t}, {w.Tid}");
        w.L($"s_lshr_b32 {wave}, {t}, 6");

        // The wave's group of values (wave / wSets) and its 64 rows of W (wave mod wSets); the lane's row (clamped into W)
        // and its first byte; the wave's place in W's LDS ([kk][row], kk = perWave · group + i, its rows 64 · half on).
        string lane = w.V(), wRow = w.V(), lastW = w.S(), wOffset = w.V(), wSlot = w.V(), waveW = w.S(), group = w.S(), half = w.S(), wFirst = w.S();
        w.L($"v_and_b32_e32 {lane}, 63, {w.Tid}");
        w.L($"s_sub_u32 {lastW}, {n}, 1");
        w.L($"s_and_b32 {half}, {wave}, {wSets - 1}");
        w.L($"s_lshr_b32 {group}, {wave}, {wSets / 2}");
        w.L($"s_lshl_b32 {wFirst}, {half}, 6");
        w.L($"s_add_u32 {wFirst}, {wFirst}, {col0}");
        w.L($"v_add_u32_e32 {wRow}, {wFirst}, {lane}");
        w.L($"v_min_u32_e32 {wRow}, {lastW}, {wRow}");
        w.L($"v_mul_lo_u32 {wOffset}, {wRow}, {rowBytes}");
        w.L($"s_mul_i32 {waveW}, {group}, {Literal(perWave * wRowBytes)}");
        w.L($"s_lshl_b32 {half}, {half}, 8");
        w.L($"s_add_u32 {waveW}, {waveW}, {half}");
        w.L($"v_lshlrev_b32_e32 {wSlot}, 2, {lane}");
        w.L($"v_add_u32_e32 {wSlot}, {waveW}, {wSlot}                  ; W's LDS place of the wave's values");

        // The lane's rows of x (lane and lane + 64; rows past m read row m - 1), each one's two parts' first byte (its wave's
        // 16 bytes and 64 on), and their LDS place ([kk][row], kk = 4 · wave + j and 16 + 4 · wave + j; the second row 64 on).
        string lastX = w.S(), xSlot = w.V(), waveX = w.S(), waveSlot = w.S();
        var xReads = new string[xSets];
        w.L($"s_sub_u32 {lastX}, {m}, 1");
        w.L($"s_lshl_b32 {waveX}, {wave}, 4");
        for (int s = 0; s < xSets; s++)
        {
            string xRow = w.V();
            xReads[s] = w.V();
            w.L($"v_add_u32_e32 {xRow}, {row0}, {lane}");
            if (s > 0)
            {
                w.L($"v_add_u32_e32 {xRow}, {64 * s}, {xRow}");
            }

            w.L($"v_min_u32_e32 {xRow}, {lastX}, {xRow}");
            w.L($"v_mul_lo_u32 {xReads[s]}, {xRow}, {k}");
            w.L($"v_lshlrev_b32_e32 {xReads[s]}, 2, {xReads[s]}");
            w.L($"v_add_u32_e32 {xReads[s]}, {waveX}, {xReads[s]}        ; the row, its wave's 16 bytes of a step");
        }

        w.L($"s_mul_i32 {waveSlot}, {wave}, {Literal(4 * xRowBytes)}");
        w.L($"s_add_u32 {waveSlot}, {waveSlot}, {Literal(wBytes)}");
        w.L($"v_lshlrev_b32_e32 {xSlot}, 2, {lane}");
        w.L($"v_add_u32_e32 {xSlot}, {waveSlot}, {xSlot}                 ; x's LDS place of the lane's parts");

        int outputs = RowsAThread * colsAThread;
        string[] acc = new string[outputs];
        for (int i = 0; i < outputs; i++)
        {
            acc[i] = w.V();
            w.L($"v_mov_b32_e32 {acc[i]}, 0");
        }

        string tx = w.V(), ty = w.V(), aRead = w.V(), bRead = w.V();
        w.L($"v_and_b32_e32 {tx}, 15, {w.Tid}               ; this thread's rows of W (tx) and of x (ty)");
        w.L($"v_lshrrev_b32_e32 {ty}, 4, {w.Tid}");
        w.L($"v_lshlrev_b32_e32 {aRead}, 4, {ty}");
        w.L($"v_lshlrev_b32_e32 {bRead}, 4, {tx}");

        // The step fetched into registers: x's two parts of each of its rows, the wave's values of W.
        var xParts = new int[xSets, 2];
        for (int s = 0; s < xSets; s++)
        {
            (xParts[s, 0], xParts[s, 1]) = (w.Range(4), w.Range(4));
        }

        var wv = new string[perWave];
        for (int i = 0; i < perWave; i++)
        {
            wv[i] = w.V();
        }

        // The step's pattern and chunk (as described_tile walks them), and whether a step was fetched before.
        int chunks = Math.Max(1, plan.PatternValues / Depth);

        // The late forms: each branch's loads of W (LateWide) and the registers they share.
        var layout = late ? LateWide(plan, chunks, groups, perWave) : null;
        int raw = layout is null ? 0 : w.Range(Math.Max(1, layout.Registers));
        string k0 = w.S(), chunk = w.S(), unit = w.S(), one = w.S(), started = w.S(), k0Bytes = w.S();
        w.L($"s_mov_b32 {k0}, 0");
        w.L($"s_mov_b32 {unit}, 0                                    ; the step's (first) pattern of the row");
        w.L($"s_mov_b32 {chunk}, 0                                   ; and its chunk of 32 values");
        w.L($"s_mov_b32 {started}, 0");
        w.L($"s_branch .Lfetch");

        // The step's x and W from the registers into the LDS (the late forms' W decoded here first, from its words loaded
        // before the step's products), then every product waits for them.
        w.Label(".Lstep");
        if (layout is not null)
        {
            DecodeWide(w, plan, chunks, chunk, group, groups, wOffset, weights, tables, wv, layout, raw);
        }

        for (int s = 0; s < xSets; s++)
        {
            for (int j = 0; j < 4; j++)
            {
                w.L($"ds_write_b32 {xSlot}, %v{xParts[s, 0] + j}{ProductWriter.Offset(j * xRowBytes + 256 * s)}");
                w.L($"ds_write_b32 {xSlot}, %v{xParts[s, 1] + j}{ProductWriter.Offset((16 + j) * xRowBytes + 256 * s)}");
            }
        }

        for (int i = 0; i < perWave; i++)
        {
            w.L($"ds_write_b32 {wSlot}, {wv[i]}{ProductWriter.Offset(i * wRowBytes)}");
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

        // The next step's x (two 16-byte loads a row) and W (the wave's values, decoded after every load they need is issued),
        // into the registers.
        w.Label(".Lfetch");
        w.L($"s_lshl_b32 {k0Bytes}, {k0}, 2");
        for (int s = 0; s < xSets; s++)
        {
            string xAt = w.V();
            w.L($"v_add_u32_e32 {xAt}, {k0Bytes}, {xReads[s]}");
            w.L($"global_load_dwordx4 %v[{xParts[s, 0]}:{xParts[s, 0] + 3}], {xAt}, {xBase}");
            w.L($"global_load_dwordx4 %v[{xParts[s, 1]}:{xParts[s, 1] + 3}], {xAt}, {xBase} offset:64");
        }

        if (layout is null)
        {
            FetchWide(w, plan, chunks, chunk, unit, group, groups, wOffset, weights, tables, wv);
        }
        else
        {
            IssueWide(w, plan, chunks, chunk, unit, group, groups, wOffset, weights, layout, raw);
        }

        w.L($"s_cmp_eq_u32 {started}, 0");
        w.L($"s_mov_b32 {started}, 1");
        w.L($"s_cbranch_scc1 .Lstep                                  ; the first step: nothing in the LDS yet");

        // Every thread: its outputs' products of the step's 32 values, in k's order (described_tile's): for each k, x's 8 rows
        // (two 16-byte reads, 64 rows apart) and W's (one or two), the reads of k + 1 issued before the products of k.
        w.Label(".Lcompute");
        int bReads = colsAThread / 4;
        (int A, int B) Read(int kk)
        {
            int ra = w.Range(RowsAThread), rb = w.Range(colsAThread);
            for (int h = 0; h < RowsAThread / 4; h++)
            {
                w.L($"ds_read_b128 %v[{ra + 4 * h}:{ra + 4 * h + 3}], {aRead}{ProductWriter.Offset(wBytes + xRowBytes * kk + 256 * h)}");
            }

            for (int h = 0; h < bReads; h++)
            {
                w.L($"ds_read_b128 %v[{rb + 4 * h}:{rb + 4 * h + 3}], {bRead}{ProductWriter.Offset(wRowBytes * kk + 256 * h)}");
            }

            return (ra, rb);
        }

        var now = Read(0);
        for (int kk = 0; kk < Depth; kk++)
        {
            // A block a k: a load's registers are none another load of its block wrote (the assembler's rule).
            w.Label(string.Create(CultureInfo.InvariantCulture, $".Lk{kk}"));
            var next = kk + 1 < Depth ? Read(kk + 1) : default;
            for (int i = 0; i < RowsAThread; i++)
            {
                for (int j = 0; j < colsAThread; j++)
                {
                    w.L($"v_fma_f32 {acc[colsAThread * i + j]}, %v{now.A + i}, %v{now.B + j}, {acc[colsAThread * i + j]}");
                }
            }

            now = next;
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
        for (int i = 0; i < RowsAThread; i++)
        {
            for (int j = 0; j < colsAThread; j++)
            {
                string r = w.V(), c2 = w.V();
                w.L($"v_add_u32_e32 {r}, {Literal((i & 3) + 64 * (i >> 2))}, {rowsOut}");
                w.L($"v_add_u32_e32 {c2}, {Literal((j & 3) + 64 * (j >> 2))}, {colsOut}");
                w.L($"v_cmp_gt_u32_e64 {mask}, {m}, {r}");
                w.L($"v_cmp_gt_u32_e64 {inside}, {n}, {c2}");
                w.L($"s_and_b64 {mask}, {mask}, {inside}");
                w.L($"s_and_saveexec_b64 {savedS}, {mask}");
                w.L($"v_mul_lo_u32 {address}, {r}, {n}");
                w.L($"v_add_u32_e32 {address}, {address}, {c2}");
                w.L($"v_lshlrev_b32_e32 {address}, 2, {address}");
                w.L($"global_store_dword {address}, {acc[colsAThread * i + j]}, {yBase}");
                w.L($"s_or_b64 exec, exec, {savedS}");
            }
        }

        w.L($"s_endpgm");
        return w.Source();
    }

    // The wave's values of the step's 32 of its lane's row of W into `wv` (FetchW's reading, `wv.Length` values a wave of
    // `groups` groups, the wave's `group`): a branch for each chunk of a pattern and each group (both uniform), its values'
    // loads issued first (UnitReader.Preload), then each decoded.
    private static void FetchWide(ProductWriter w, HipTypePlan plan, int chunks, string chunk, string unit, string group, int groups, string wOffset, string weights,
        string tables, string[] wv)
    {
        const int Depth = DescribedDepth;
        int perWave = wv.Length;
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

            for (int g = 0; g < groups; g++)
            {
                string nextGroup = w.NewLabel();
                if (g < groups - 1)
                {
                    w.L($"s_cmp_eq_u32 {group}, {g}");
                    w.L($"s_cbranch_scc0 {nextGroup}");
                }

                // The group's values: the step's values perWave · g on, of the chunk's pattern (or of the patterns a step takes).
                var readers = new UnitReader?[Math.Max(1, Depth / plan.PatternValues)];
                var places = new (UnitReader Reader, int Value)[perWave];
                for (int i = 0; i < perWave; i++)
                {
                    int step = perWave * g + i, pattern = chunks > 1 ? 0 : step / plan.PatternValues, v = chunks > 1 ? c * Depth + step : step % plan.PatternValues;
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

                for (int i = 0; i < perWave; i++)
                {
                    w.L($"v_mov_b32_e32 {wv[i]}, {places[i].Reader.Value(places[i].Value)}");
                }

                w.L($"s_branch {done}");
                w.Label(nextGroup);
            }

            if (chunks > 1 && c < chunks - 1)
            {
                w.Label(nextChunk);
            }
        }

        w.Label(done);
    }

    // A late form's loads of W: for each chunk and group (the fetch's branches), each pattern the step's values read, its
    // loads (a 16-byte run of the pattern, or a word) at their places in the registers every branch shares; the most
    // registers a branch takes. The words are those the branch's values read as the reader decodes them (a run of decode
    // into no text, each word it asks recorded), each loaded as the reader would load it.
    private sealed record WideLayout(WideLoad[][][] Loads, int Registers);

    // A load of a late form's fetch: of the step's pattern `Pattern`, its 16-byte run `At` (Run) or word `At`, into the
    // shared registers from `Slot`.
    private readonly record struct WideLoad(int Pattern, bool Run, int At, int Slot);

    private static WideLayout LateWide(HipTypePlan plan, int chunks, int groups, int perWave)
    {
        const int Depth = DescribedDepth;
        int quads = plan.WordPatterns && !plan.Periodic && plan.PatternBytes % 16 == 0 ? plan.PatternBytes / 16 : 0;    // (UnitReader's runs)
        var loads = new WideLoad[chunks][][];
        int most = 0;
        for (int c = 0; c < chunks; c++)
        {
            loads[c] = new WideLoad[groups][];
            for (int g = 0; g < groups; g++)
            {
                int patterns = Math.Max(1, Depth / plan.PatternValues);
                var asked = new bool[patterns][];
                var dry = new DryText();
                var readers = new UnitReader?[patterns];
                for (int i = 0; i < perWave; i++)
                {
                    int step = perWave * g + i, pattern = chunks > 1 ? 0 : step / plan.PatternValues, v = chunks > 1 ? c * Depth + step : step % plan.PatternValues;
                    var words = asked[pattern] ??= new bool[WideWords(plan)];
                    readers[pattern] ??= new UnitReader(dry, new Temps(dry), plan, "s[0:1]", "s[2:3]", "v0", "v0", loaded: word =>
                    {
                        words[word] = true;
                        return "v0";
                    });
                    _ = readers[pattern]!.Value(v);
                }

                var list = new List<WideLoad>();
                int slot = 0;
                for (int p = 0; p < patterns; p++)
                {
                    if (asked[p] is not { } words)
                    {
                        continue;
                    }

                    for (int run = 0; run < quads; run++)
                    {
                        if (words[4 * run] || words[4 * run + 1] || words[4 * run + 2] || words[4 * run + 3])
                        {
                            list.Add(new WideLoad(p, true, run, slot));
                            slot += 4;
                        }
                    }

                    for (int word = 4 * quads; word < words.Length; word++)
                    {
                        if (words[word])
                        {
                            list.Add(new WideLoad(p, false, word, slot++));
                        }
                    }
                }

                loads[c][g] = [.. list];
                most = Math.Max(most, slot);
            }
        }

        return new WideLayout(loads, most);
    }

    // The words a late form's reader may ask of a pattern (its reader's: the pattern's words and the one past them, for a
    // join at its last), each a place in the layout's marks and the decode's registers.
    private static int WideWords(HipTypePlan plan) => (plan.PatternBytes + 3) / 4 + 2;

    // A late form's fetch: the wave's branch's loads of the step's W (WideLayout) into the shared registers from `raw`, as
    // FetchWide's branches walk the chunk and the group; nothing decoded.
    private static void IssueWide(ProductWriter w, HipTypePlan plan, int chunks, string chunk, string unit, string group, int groups, string wOffset, string weights,
        WideLayout layout, int raw)
    {
        var text = new ProductText(w);
        string unitBytes = w.S(), offset = w.V(), done = w.NewLabel();
        w.L($"s_mul_i32 {unitBytes}, {unit}, {Literal(plan.PatternBytes)}");
        w.L($"v_add_u32_e32 {offset}, {unitBytes}, {wOffset}            ; the step's first pattern's first byte");
        WideBranches(w, chunks, chunk, group, groups, done, (c, g) =>
        {
            var at = new string?[Math.Max(1, DescribedDepth / plan.PatternValues)];
            foreach (var load in layout.Loads[c][g])
            {
                if (at[load.Pattern] is not { } first)
                {
                    first = offset;
                    if (load.Pattern > 0)
                    {
                        first = w.V();
                        w.L($"v_add_u32_e32 {first}, {Literal(load.Pattern * plan.PatternBytes)}, {offset}");
                    }

                    at[load.Pattern] = first;
                }

                string near = Near(text, first, load.Run ? 16 * load.At : 4 * load.At, out int imm);
                if (load.Run)
                {
                    w.L($"global_load_dwordx4 %v[{raw + load.Slot}:{raw + load.Slot + 3}], {near}, {weights}{ProductWriter.Offset(imm)}");
                }
                else
                {
                    w.L($"global_load_dword %v{raw + load.Slot}, {near}, {weights}{ProductWriter.Offset(imm)}");
                }
            }
        });
    }

    // A late form's decode: the wave's branch's values of the step's W from the shared registers (each word where its load
    // put it) into `wv`, by the reader FetchWide's branch decodes them with.
    private static void DecodeWide(ProductWriter w, HipTypePlan plan, int chunks, string chunk, string group, int groups, string wOffset, string weights, string tables,
        string[] wv, WideLayout layout, int raw)
    {
        const int Depth = DescribedDepth;
        int perWave = wv.Length;
        var text = new ProductText(w);
        var temps = new Temps(text);
        string done = w.NewLabel();
        WideBranches(w, chunks, chunk, group, groups, done, (c, g) =>
        {
            int patterns = Math.Max(1, Depth / plan.PatternValues);
            var places = new string?[patterns][];
            foreach (var load in layout.Loads[c][g])
            {
                var held = places[load.Pattern] ??= new string?[WideWords(plan)];
                for (int j = 0; j < (load.Run ? 4 : 1); j++)
                {
                    held[load.Run ? 4 * load.At + j : load.At] = string.Create(CultureInfo.InvariantCulture, $"%v{raw + load.Slot + j}");
                }
            }

            var readers = new UnitReader?[patterns];
            for (int i = 0; i < perWave; i++)
            {
                int step = perWave * g + i, pattern = chunks > 1 ? 0 : step / plan.PatternValues, v = chunks > 1 ? c * Depth + step : step % plan.PatternValues;
                var held = places[pattern];
                readers[pattern] ??= new UnitReader(text, temps, plan, weights, tables, wOffset, wOffset, loaded: word =>
                    held?[word] ?? throw new InvalidOperationException($"The late decode asked word {word} of a pattern its fetch did not load."));
                w.L($"v_mov_b32_e32 {wv[i]}, {readers[pattern]!.Value(v)}");
            }
        });
    }

    // FetchWide's branches: one for each chunk of a pattern and each group (both uniform), `body(chunk, group)` in each,
    // then a branch to `done`.
    private static void WideBranches(ProductWriter w, int chunks, string chunk, string group, int groups, string done, Action<int, int> body)
    {
        for (int c = 0; c < chunks; c++)
        {
            string nextChunk = w.NewLabel();
            if (chunks > 1 && c < chunks - 1)
            {
                w.L($"s_cmp_eq_u32 {chunk}, {c}");
                w.L($"s_cbranch_scc0 {nextChunk}");
            }

            for (int g = 0; g < groups; g++)
            {
                string nextGroup = w.NewLabel();
                if (g < groups - 1)
                {
                    w.L($"s_cmp_eq_u32 {group}, {g}");
                    w.L($"s_cbranch_scc0 {nextGroup}");
                }

                body(c, g);
                w.L($"s_branch {done}");
                w.Label(nextGroup);
            }

            if (chunks > 1 && c < chunks - 1)
            {
                w.Label(nextChunk);
            }
        }

        w.Label(done);
    }

    // A text that keeps nothing (a late form's run of decode that records the words it asks): fresh names, no lines.
    private sealed class DryText : IGcnText
    {
        private int _next = 1000;

        public string V() => string.Create(CultureInfo.InvariantCulture, $"%v{_next++}");

        public string S() => string.Create(CultureInfo.InvariantCulture, $"%s{_next++}");

        public string SPair() => string.Create(CultureInfo.InvariantCulture, $"%s[{_next++}:{_next++}]");

        public int Range(int count)
        {
            int first = _next;
            _next += count;
            return first;
        }

        public void L(FormattableString line)
        {
        }

        public void Label(string label)
        {
        }

        public string NewLabel() => string.Create(CultureInfo.InvariantCulture, $".Ldry{_next++}");
    }
}
