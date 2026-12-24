// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Numerics;

namespace Idrak.Gpu.Hip;

// HIP's described lane in GCN: the stored product y [m, n] = x [m, k] · Wᵀ, W's n rows of k values stored as a type whose
// description alone (HipTypePlan) says how its values read, decoded in registers a pattern at a time (a whole number of the
// type's units: no type's name, nothing widened in memory). The kernels are written per type the first time a device
// multiplies it (HipBackend.Described.cs).
//
// - described_rows_{key}_m{M}_l{L}: few rows (decoding): L lanes of a wave a row of W (8, 16, 32 or 64; 64 / L rows a
//   wave, four waves a block), lane j decoding the row's patterns j, j + L, ... in turn and adding each value's product
//   with M rows of x (rows past m read row m − 1 and are not stored; x four values a load; a lane past its row's patterns
//   adding nothing: its adds under EXEC narrowed to the valid lanes); each output's sum taken over
//   k in increasing order within a lane, then the L lanes' sums by one tree of a fixed shape in the wave's LDS (rule 86:
//   the same bits on every grid and every wave order). Grid: x = ⌈n / (4 · 64 / L)⌉, y = ⌈m / M⌉. The grouped kernels
//   (described_many2/3: 2 or 3 weights of one type, the blocks partitioned among them) and the gate/up pair's
//   (described_gated: both weights' rows, then act(gate) · up as PointwiseWriter.Gated computes it) are its forms.
// - described_tile_{key}: many rows (a prompt): 64 rows of x by 64 rows of W a block of 256, k in steps of 32 values: the
//   first wave decodes the step's 32 values of its block's 64 rows of W into LDS (a work-item a row: a pattern's chunk of
//   32 values, or the patterns 32 values take), the other three read x's 64 rows of the step into LDS; then every
//   work-item adds its 4 × 4 outputs' 32 products in k's order (ds_read_b128 a step). Each output's sum is over k in
//   order: the same bits on every grid. Taken where a pattern's values are a whole number of steps or a step a whole
//   number of patterns, and a row a whole number of steps. Grid: x = ⌈n / 64⌉, y = ⌈m / 64⌉.
//
// A pattern is read from its first byte on: its words loaded as they are first needed (a pattern not on a whole word,
// from the word below its first byte and joined in pairs by its byte's shift: v_alignbit_b32; a word past its last byte
// never read). A value's code is its fields joined (v_bfe_u32 within a word, v_alignbit_b32 across two; a radix's digit by
// its byte's arithmetic), its number by the plan's reading (HipRead), each factor's number once a chunk; the value is the
// number times the scales' numbers in order, less (or plus) the minimums' product, in float32.
internal static partial class GcnKernels
{
    /// <summary>The x rows a <c>described_rows</c> launch takes, in the order its variants are numbered.</summary>
    internal static ReadOnlySpan<int> DescribedRows => [1, 2, 4, 8];

    /// <summary>The lanes a row of W takes in a <c>described_rows</c> kernel, in the order its variants are numbered.</summary>
    internal static ReadOnlySpan<int> DescribedLanes => [8, 16, 32, 64];

    /// <summary>Threads of a described kernel's block (four waves).</summary>
    internal const int DescribedThreads = 256;

    /// <summary>Rows of x and of W a <c>described_tile</c> block takes, and the values of k a step.</summary>
    internal const int DescribedTile = 64, DescribedDepth = 32;

    /// <summary>The described kernels' arguments: x, w, y, the type's tables; m, n, k, the patterns a row of W holds, its bytes.</summary>
    internal static readonly GcnArgument[] DescribedArguments =
    [
        GcnArgument.Buffer(0, "x"), GcnArgument.Buffer(8, "w"), GcnArgument.Buffer(16, "y"), GcnArgument.Buffer(24, "tables"),
        GcnArgument.Value(32, 4, "m"), GcnArgument.Value(36, 4, "n"), GcnArgument.Value(40, 4, "k"), GcnArgument.Value(44, 4, "units"),
        GcnArgument.Value(48, 4, "rowbytes"),
    ];

    /// <summary>W rows a <c>described_rows</c> block takes with <paramref name="lanes"/> lanes a row.</summary>
    internal static int DescribedRowsPerBlock(int lanes) => DescribedThreads / lanes;

    /// <summary>Whether <paramref name="plan"/>'s patterns fit the tile's steps (a pattern a whole number of steps, or a step a whole number of patterns).</summary>
    internal static bool DescribedTiles(HipTypePlan plan) =>
        plan.PatternValues % DescribedDepth == 0 || DescribedDepth % plan.PatternValues == 0;

    /// <summary>
    /// The name of <paramref name="plan"/>'s few-row kernel of <paramref name="rows"/> rows of x and <paramref name="lanes"/>
    /// lanes a row, a pattern shared by <paramref name="split"/> of them (1: a lane a pattern); <paramref name="quads"/>: a
    /// periodic plan's fields read 16 bytes at a time, its factors once a row (GcnKernels.RowsQuads.cs).
    /// </summary>
    internal static string DescribedRowsName(HipTypePlan plan, int rows, int lanes, int split = 1, int ahead = 0, bool quads = false) =>
        string.Create(CultureInfo.InvariantCulture, $"described_rows_{plan.NamePart}_m{rows}_l{lanes}{SplitSuffix(split)}{AheadSuffix(ahead)}{QuadsSuffix(quads)}");

    // A few-row form's name's part for a pattern shared by `split` lanes ("" for a lane a pattern).
    private static string SplitSuffix(int split) => split > 1 ? string.Create(CultureInfo.InvariantCulture, $"_s{split}") : "";

    // A few-row form's name's part for its loads issued ahead: "_p" a round's at once, "_a" a block ahead, "" as needed.
    private static string AheadSuffix(int ahead) => ahead == RowsAheadRound ? "_p" : ahead > 0 ? "_a" : "";

    /// <summary>
    /// A few-row form's loads issued ahead (RowsProduct's `ahead`): the next block of four values' W words and x a block
    /// ahead of its decode (two blocks in flight), or every block of the lane's round before the first is decoded.
    /// </summary>
    internal const int RowsAheadBlock = 1, RowsAheadRound = int.MaxValue;

    /// <summary>The most blocks of four values a lane's round may take for its loads to be issued all at once (a block's x in four registers a row of x).</summary>
    internal const int RowsAheadRoundBlocks = 8;

    /// <summary>
    /// Whether <paramref name="plan"/>'s few-row forms of <paramref name="rows"/> rows of x, a pattern shared by
    /// <paramref name="split"/> lanes, are offered with their loads issued <paramref name="ahead"/> (one row of x: a
    /// decoding step's; a round's at once where its blocks of four values are at most <see cref="RowsAheadRoundBlocks"/>).
    /// </summary>
    internal static bool DescribedRowsAheadOffered(HipTypePlan plan, int rows, int split, int ahead) =>
        rows == 1 && plan.Readable && (ahead == RowsAheadBlock || ahead == RowsAheadRound && (plan.PatternValues + 4 * split - 1) / (4 * split) <= RowsAheadRoundBlocks);

    /// <summary>The lanes a few-row kernel may split a pattern among (HipTypePlan.SplitSteps), in the order its variants are numbered.</summary>
    internal static ReadOnlySpan<int> DescribedSplits => [4, 8, 16];

    /// <summary>Whether <paramref name="plan"/>'s few-row kernel of <paramref name="lanes"/> lanes a row splits a pattern among <paramref name="split"/> of them.</summary>
    internal static bool DescribedSplitOffered(HipTypePlan plan, int lanes, int split) =>
        split <= lanes && lanes % split == 0 && plan.SplitSteps(split) is not null;

    /// <summary>The name of <paramref name="plan"/>'s tiled kernel.</summary>
    internal static string DescribedTileName(HipTypePlan plan) => string.Create(CultureInfo.InvariantCulture, $"described_tile_{plan.NamePart}");

    // ---- described_rows ---------------------------------------------------------------------------------------------

    /// <summary>
    /// The grouped kernels' arguments: x; the weights w0 to w2 and their outputs y0 to y2 (a group of 2 a third's unused);
    /// hidden (the gate/up pair's act(gate) · up); the type's tables; m, k, the patterns a row holds, a row's bytes; each
    /// weight's rows n0 to n2; the first block of the second and the third weight (b1, b2).
    /// </summary>
    internal static readonly GcnArgument[] DescribedManyArguments =
    [
        GcnArgument.Buffer(0, "x"), GcnArgument.Buffer(8, "w0"), GcnArgument.Buffer(16, "w1"), GcnArgument.Buffer(24, "w2"),
        GcnArgument.Buffer(32, "y0"), GcnArgument.Buffer(40, "y1"), GcnArgument.Buffer(48, "y2"), GcnArgument.Buffer(56, "hidden"),
        GcnArgument.Buffer(64, "tables"), GcnArgument.Value(72, 4, "m"), GcnArgument.Value(76, 4, "k"), GcnArgument.Value(80, 4, "units"),
        GcnArgument.Value(84, 4, "rowbytes"), GcnArgument.Value(88, 4, "n0"), GcnArgument.Value(92, 4, "n1"), GcnArgument.Value(96, 4, "n2"),
        GcnArgument.Value(100, 4, "b1"), GcnArgument.Value(104, 4, "b2"),
    ];

    /// <summary>The name of <paramref name="plan"/>'s grouped kernel of <paramref name="products"/> weights (a pattern shared by <paramref name="split"/> lanes).</summary>
    internal static string DescribedManyName(HipTypePlan plan, int rows, int lanes, int products, int split = 1, int ahead = 0, bool quads = false) =>
        string.Create(CultureInfo.InvariantCulture, $"described_many{products}_{plan.NamePart}_m{rows}_l{lanes}{SplitSuffix(split)}{AheadSuffix(ahead)}{QuadsSuffix(quads)}");

    /// <summary>The name of <paramref name="plan"/>'s gate/up pair kernel of activation <paramref name="activation"/> (a pattern shared by <paramref name="split"/> lanes).</summary>
    internal static string DescribedGatedName(HipTypePlan plan, int rows, int lanes, int activation, int split = 1, int ahead = 0, bool quads = false) =>
        string.Create(CultureInfo.InvariantCulture, $"described_gated{activation}_{plan.NamePart}_m{rows}_l{lanes}{SplitSuffix(split)}{AheadSuffix(ahead)}{QuadsSuffix(quads)}");

    /// <summary>
    /// The few-row kernel of <paramref name="plan"/> (see the file's header); <paramref name="split"/> over 1: a pattern
    /// shared by that many of a row's lanes (DescribedSplitOffered), lane t of them decoding its runs of four values
    /// (HipTypePlan.SplitSteps), so neighbouring lanes read neighbouring words of the pattern and of x; <paramref name="quads"/>:
    /// a periodic plan's fields read 16 bytes at a time and its factors once a row (DescribedQuadsOffered), the same bits;
    /// <paramref name="ahead"/>: its loads issued ahead (<see cref="RowsAheadBlock"/> or <see cref="RowsAheadRound"/>; 0 as
    /// needed), its sums the same bits.
    /// </summary>
    internal static GcnKernelSource DescribedRowsKernel(HipTypePlan plan, int rows, int lanes, int split = 1, int ahead = 0, bool quads = false) => RowsKernel(plan, rows, lanes, 1, -1, split, ahead, quads);

    /// <summary>
    /// The grouped few-row kernel of <paramref name="plan"/>: <paramref name="products"/> (2 or 3) weights of one type over
    /// one x in one launch, the blocks below b1 the first weight's rows, then the second's and the third's, each output the
    /// few-row kernel's of the same rows, lanes, <paramref name="split"/> and <paramref name="ahead"/>, bit for bit.
    /// </summary>
    internal static GcnKernelSource DescribedManyKernel(HipTypePlan plan, int rows, int lanes, int products, int split = 1, int ahead = 0, bool quads = false) =>
        products is 2 or 3 ? RowsKernel(plan, rows, lanes, products, -1, split, ahead, quads)
            : throw new ArgumentOutOfRangeException(nameof(products), products, "A group of 2 or 3 weights.");

    /// <summary>
    /// The gate/up pair's kernel of <paramref name="plan"/>: each lane's row of the gate (w0) and of the up (w1), both of n0
    /// rows, decoded and summed together, the sums stored to y0 and y1 (the few-row kernel's bits at the same rows, lanes,
    /// <paramref name="split"/> and <paramref name="ahead"/>) and hidden = act(gate) · up as GatedActivation computes it
    /// (<paramref name="activation"/>: 0 SiLU, 1 tanh GELU, 2 ReLU, 3 tanh · sigmoid; PointwiseWriter.Gated's sequence).
    /// </summary>
    internal static GcnKernelSource DescribedGatedKernel(HipTypePlan plan, int rows, int lanes, int activation, int split = 1, int ahead = 0, bool quads = false) =>
        activation is >= 0 and < 4 ? RowsKernel(plan, rows, lanes, 2, activation, split, ahead, quads) : throw new ArgumentOutOfRangeException(nameof(activation), activation, "0 to 3.");

    // The few-row kernels (see the file's header): one weight (products 1), a group of weights in one launch (2 or 3, the
    // blocks partitioned among them), or the gate/up pair (activation 0 to 3: both weights' rows by each lane).
    private static GcnKernelSource RowsKernel(HipTypePlan plan, int rows, int lanes, int products, int activation, int split = 1, int ahead = 0, bool quads = false)
    {
        if (!plan.Readable || !DescribedRows.Contains(rows) || !DescribedLanes.Contains(lanes))
        {
            throw new ArgumentException($"No described few-row kernel of {rows} rows and {lanes} lanes for this type ({plan.Reason ?? "readable"}).");
        }

        if (ahead != 0 && !DescribedRowsAheadOffered(plan, rows, split, ahead))
        {
            throw new ArgumentException($"No described few-row form of {rows} rows with its loads issued {(ahead == RowsAheadRound ? "a round" : "a block")} ahead for this type.");
        }

        bool grouped = products > 1, gated = activation >= 0;
        int sets = gated ? 2 : 1;                                          // the sums a lane keeps for each row of x
        var w = new ProductWriter(gated ? DescribedGatedName(plan, rows, lanes, activation, split, ahead, quads)
            : grouped ? DescribedManyName(plan, rows, lanes, products, split, ahead, quads) : DescribedRowsName(plan, rows, lanes, split, ahead, quads));
        // Each wave's own LDS: `sets · rows` rows of 128 floats (the tree's lanes past the stride read the upper half, never written).
        w.Head(grouped ? DescribedManyArguments : DescribedArguments, DescribedThreads, lds: 4 * sets * rows * 128 * 4, workgroupIds: 2);
        string m = w.Scalar("m"), k = w.Scalar("k"), units = w.Scalar("units"), rowBytes = w.Scalar("rowbytes");
        string xBase = w.Pointer("x"), tables = w.Pointer("tables");
        string n, group;
        string[] weights, outputs;
        string? hidden = null;
        var activationText = new System.Text.StringBuilder();
        string g = "", up = "", h = "";
        if (!grouped)
        {
            (n, group, weights, outputs) = (w.Scalar("n"), w.GroupX, [w.Pointer("w")], [w.Pointer("y")]);
        }
        else if (gated)
        {
            (n, group, weights, outputs, hidden) = (w.Scalar("n0"), w.GroupX, [w.Pointer("w0"), w.Pointer("w1")], [w.Pointer("y0"), w.Pointer("y1")], w.Pointer("hidden"));
            (g, up, h) = GatedText(w, activation, activationText);
        }
        else
        {
            // The block's weight: the first below b1, the second below b2, the third past it.
            string chosen = w.SPair(), output = w.SPair(), start = w.S();
            (n, group) = (w.S(), w.S());
            w.L($"s_cmp_lt_u32 {w.GroupX}, {w.Scalar("b1")}");
            w.L($"s_cselect_b64 {chosen}, {w.Pointer("w0")}, {w.Pointer("w1")}");
            w.L($"s_cselect_b64 {output}, {w.Pointer("y0")}, {w.Pointer("y1")}");
            w.L($"s_cselect_b32 {n}, {w.Scalar("n0")}, {w.Scalar("n1")}");
            w.L($"s_cselect_b32 {start}, 0, {w.Scalar("b1")}");
            if (products == 3)
            {
                w.L($"s_cmp_lt_u32 {w.GroupX}, {w.Scalar("b2")}");
                w.L($"s_cselect_b64 {chosen}, {chosen}, {w.Pointer("w2")}");
                w.L($"s_cselect_b64 {output}, {output}, {w.Pointer("y2")}");
                w.L($"s_cselect_b32 {n}, {n}, {w.Scalar("n2")}");
                w.L($"s_cselect_b32 {start}, {start}, {w.Scalar("b2")}");
            }

            w.L($"s_sub_u32 {group}, {w.GroupX}, {start}                  ; the block among its weight's");
            (weights, outputs) = ([chosen], [output]);
        }

        int perWave = 64 / lanes, shift = BitOperations.Log2((uint)lanes);
        string lane = w.V(), wave = w.S(), t = w.S(), first = w.S(), column = w.V(), part = w.V(), last = w.S(), readRow = w.V();
        w.L($"v_and_b32_e32 {lane}, 63, {w.Tid}");
        w.L($"v_readfirstlane_b32 {t}, {w.Tid}");
        w.L($"s_lshr_b32 {wave}, {t}, 6");
        w.L($"s_mul_i32 {first}, {group}, {4 * perWave}");
        w.L($"s_mul_i32 {t}, {wave}, {perWave}");
        w.L($"s_add_u32 {first}, {first}, {t}                       ; the wave's first row of W");
        w.L($"v_lshrrev_b32_e32 {column}, {shift}, {lane}");
        w.L($"v_add_u32_e32 {column}, {first}, {column}               ; the lane's row of W (y's column)");
        w.L($"v_and_b32_e32 {part}, {lanes - 1}, {lane}               ; the lane's place among its row's lanes");
        w.L($"s_sub_u32 {last}, {n}, 1");
        w.L($"v_min_u32_e32 {readRow}, {last}, {column}               ; a row past n reads the last (and is not stored)");

        string rg = w.S(), lastX = w.S();
        w.L($"s_mul_i32 {rg}, {w.GroupY}, {rows}");
        w.L($"s_sub_u32 {lastX}, {m}, 1");
        string[] xRows = new string[rows];
        for (int i = 0; i < rows; i++)
        {
            string r = w.S();
            w.L($"s_add_u32 {r}, {rg}, {i}");
            w.L($"s_min_u32 {r}, {r}, {lastX}");
            xRows[i] = w.Strided(xBase, r, k);
        }

        string rowOffset = w.V();
        w.L($"v_mul_lo_u32 {rowOffset}, {readRow}, {rowBytes}");
        var acc = RowsProduct(new ProductText(w), plan, rows, lanes, weights, tables, xRows, rowOffset, units, part, lane, wave, 0, split, ahead, quads);

        // The row's first lane stores its sums (and the pair's act(gate) · up), the rows of W below n and of x below m.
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
            for (int s = 0; s < sets; s++)
            {
                string yRow = w.Strided(outputs[s], r, n);
                w.L($"global_store_dword {columnBytes}, {acc[s, i]}, {yRow}");
            }

            if (hidden is not null)
            {
                w.L($"v_mov_b32_e32 {g}, {acc[0, i]}");
                w.L($"v_mov_b32_e32 {up}, {acc[1, i]}");
                w.Lines(activationText);
                string hiddenRow = w.Strided(hidden, r, n);
                w.L($"global_store_dword {columnBytes}, {h}, {hiddenRow}");
            }

            w.Label(skip);
        }

        w.Label(".Ldone");
        w.L($"s_endpgm");
        return w.Source();
    }

    // The few-row product's body (RowsKernel's, and the residual and norm pass's): each weight's sums of the lane's row of W
    // over the lane's patterns (the rounds below), then each row's lane sums by the LDS tree from `lds` on (the row's first
    // lane ends with the row's sums); the sums [weight, row of x].
    // `split` over 1: a pattern shared by that many of the row's lanes (HipTypePlan.SplitSteps): the row's lanes take
    // lanes / split patterns a round, lane t of a pattern its runs of four values c · 4 · split + 4t + i, each code field
    // read from its region (the field index's step t times further on), the factors at lane 0's places, x 16 bytes at the
    // run's own place; each lane's sum in its values' order, then the row's tree as for a lane a pattern.
    // `ahead` over 0: each block of four values' W words (UnitReader.PreloadValue) and x issued that many blocks before its
    // decode (RowsAheadRound: every block of the round before the first is decoded), so a lane's loads are in flight
    // together; the decodes and the products in the same order: the same bits.
    // `quads` (a periodic plan, DescribedQuadsOffered): each pattern's fields read 16 bytes at a time, and each weight's
    // factors (the row's, Fixed) read once before its rounds and handed to each round's reader: the same instructions on the
    // same words, so the same bits.
    private static string[,] RowsProduct(IGcnText w, HipTypePlan plan, int rows, int lanes, string[] weights, string tables, string[] xRows, string rowOffset,
        string units, string part, string lane, string wave, int lds, int split = 1, int ahead = 0, bool quads = false)
    {
        int sets = weights.Length, shift = BitOperations.Log2((uint)lanes);
        if (split > 1 && !DescribedSplitOffered(plan, lanes, split))
        {
            throw new ArgumentException($"No described few-row form of {lanes} lanes a row sharing a pattern among {split} of them for this type.");
        }

        if (quads && (split > 1 || !DescribedQuadsOffered(plan)))
        {
            throw new ArgumentException("No described few-row form reading this type's fields 16 bytes at a time (a periodic plan's, a lane a pattern).");
        }

        int[]? steps = split > 1 ? plan.SplitSteps(split) : null;
        int groups = lanes / split, groupShift = BitOperations.Log2((uint)groups);
        string t = w.S();
        string[,] acc = new string[sets, rows];
        for (int s = 0; s < sets; s++)
        {
            for (int i = 0; i < rows; i++)
            {
                acc[s, i] = w.V();
                w.L($"v_mov_b32_e32 {acc[s, i]}, 0");
            }
        }

        // The lane's patterns u = part, part + lanes, ...: rounds with every lane of the wave on (EXEC full, so no register
        // of the round's straight-line code is kept from one round to the next, and the round is one copy of its code), a
        // lane past the row's patterns reading its last, its sums left as they are (EXEC narrowed to the valid lanes for
        // the products' adds alone: the sums' registers, live through the loop anyway, the only ones written so), so each
        // sum is the valid terms' alone, bit for bit, whatever x holds. Each of a pair's weights in a loop of its own (each
        // loop's code one weight's: its branches within reach).
        var temps = new Temps(w);
        string lastUnit = w.S(), rounds = w.S();
        w.L($"s_sub_u32 {lastUnit}, {units}, 1");
        w.L($"s_add_u32 {rounds}, {units}, {groups - 1}");
        w.L($"s_lshr_b32 {rounds}, {rounds}, {groupShift}                ; the rounds: the row's patterns over the patterns a round");

        // A split lane's pattern among a round's (its first in `firstPattern`) and its place t in it: its runs of x 16 t bytes
        // on, each code field index's region t steps on: its whole words' bytes, and the bit within its first word where a
        // step is not whole words (the shift the reader joins its words at).
        string firstPattern = part;
        string? laneX = null;
        string[]? laneBytes = null;
        string?[]? laneShifts = null;
        if (steps is not null)
        {
            string place = w.V();
            firstPattern = w.V();
            w.L($"v_lshrrev_b32_e32 {firstPattern}, {BitOperations.Log2((uint)split)}, {part}       ; the lane's pattern among a round's");
            w.L($"v_and_b32_e32 {place}, {split - 1}, {part}               ; the lane's place in its pattern");
            laneX = w.V();
            w.L($"v_lshlrev_b32_e32 {laneX}, 4, {place}");
            laneBytes = new string[steps.Length];
            laneShifts = new string?[steps.Length];
            for (int j = 0; j < steps.Length; j++)
            {
                laneBytes[j] = w.V();
                if (steps[j] % 32 == 0)
                {
                    w.L($"v_mul_u32_u24_e32 {laneBytes[j]}, {Literal(steps[j] / 8)}, {place}");
                    continue;
                }

                string bit = w.V();
                laneShifts[j] = w.V();
                w.L($"v_mul_u32_u24_e32 {bit}, {Literal(steps[j])}, {place}         ; code field {j}'s first bit in the lane");
                w.L($"v_and_b32_e32 {laneShifts[j]}, 31, {bit}");
                w.L($"v_lshrrev_b32_e32 {laneBytes[j]}, 5, {bit}");
                w.L($"v_lshlrev_b32_e32 {laneBytes[j]}, 2, {laneBytes[j]}");
            }
        }

        for (int s = 0; s < sets; s++)
        {
            // The weight's factors of the row, once (quads).
            string?[]? rowFactors = quads ? new UnitReader(w, temps, plan, weights[s], tables, rowOffset, rowOffset).FixedNumbers() : null;
            string u = w.V(), round = w.S(), valid = w.SPair(), whole = w.SPair(), at = w.V(), head = w.NewLabel(), end = w.NewLabel();
            w.L($"s_mov_b32 {round}, 0");
            w.L($"v_mov_b32_e32 {u}, {firstPattern}");
            w.Label(head);
            w.L($"s_cmp_ge_u32 {round}, {rounds}");
            w.L($"s_cbranch_scc1 {end}");
            w.L($"v_cmp_gt_u32_e64 {valid}, {units}, {u}                ; a pattern of the row");
            w.L($"v_min_u32_e32 {at}, {lastUnit}, {u}");
            string offset = w.V(), xOffset = w.V();
            w.L($"v_mul_u32_u24_e32 {offset}, {Literal(plan.PatternBytes)}, {at}");
            w.L($"v_add_u32_e32 {offset}, {rowOffset}, {offset}             ; the pattern's first byte");
            w.L($"v_mul_u32_u24_e32 {xOffset}, {Literal(4 * plan.PatternValues)}, {at}");
            SplitRegions? regions = null;
            if (laneBytes is not null)
            {
                w.L($"v_add_u32_e32 {xOffset}, {laneX}, {xOffset}              ; the lane's first run of x");
                var laneOffsets = new string[laneBytes.Length];
                var mostWords = new int[laneBytes.Length];
                for (int j = 0; j < laneBytes.Length; j++)
                {
                    laneOffsets[j] = w.V();
                    w.L($"v_add_u32_e32 {laneOffsets[j]}, {laneBytes[j]}, {offset}       ; code field {j}'s region of the lane");
                    mostWords[j] = (split - 1) * steps![j] / 32;
                }

                regions = new SplitRegions(laneOffsets, laneShifts!, mostWords);
            }

            var reader = new UnitReader(w, temps, plan, weights[s], tables, offset, rowOffset, regions, quads, rowFactors);
            if (ahead > 0)
            {
                RowsBlocksAhead(w, temps, plan, rows, xRows, xOffset, reader, split, ahead, valid, whole, acc, s);
            }

            for (int v0 = ahead > 0 ? plan.PatternValues : 0; v0 < plan.PatternValues; v0 += 4 * split)
            {
                w.Label(w.NewLabel());                                    // a block of four values: its loads' registers reused by the next
                int count = Math.Min(4, plan.PatternValues - v0);
                var values = new string[count];
                for (int j = 0; j < count; j++)
                {
                    values[j] = temps.Value();
                    w.L($"v_mov_b32_e32 {values[j]}, {reader.Value(v0 + j)}");
                }

                var xs = new string[rows, count];
                for (int i = 0; i < rows; i++)
                {
                    string near = Near(w, xOffset, 4 * v0, out int imm);
                    if (count == 4)
                    {
                        int first4 = temps.Quad();
                        w.L($"global_load_dwordx4 %v[{first4}:{first4 + 3}], {near}, {xRows[i]}{ProductWriter.Offset(imm)}");
                        for (int j = 0; j < 4; j++)
                        {
                            xs[i, j] = string.Create(CultureInfo.InvariantCulture, $"%v{first4 + j}");
                        }

                        continue;
                    }

                    for (int j = 0; j < count; j++)
                    {
                        xs[i, j] = temps.Load();
                        w.L($"global_load_dword {xs[i, j]}, {near}, {xRows[i]}{ProductWriter.Offset(imm + 4 * j)}");
                    }
                }

                w.L($"s_and_saveexec_b64 {whole}, {valid}");
                for (int i = 0; i < rows; i++)
                {
                    for (int j = 0; j < count; j++)
                    {
                        w.L($"v_fma_f32 {acc[s, i]}, {xs[i, j]}, {values[j]}, {acc[s, i]}");
                    }
                }

                w.L($"s_mov_b64 exec, {whole}");
            }

            w.L($"v_add_u32_e32 {u}, {groups}, {u}");
            w.L($"s_add_u32 {round}, {round}, 1");
            w.L($"s_branch {head}");
            w.Label(end);
        }

        // Each row's lane sums by one tree in the wave's LDS: lane l adds lane l + L/2, ..., l + 1 (the row's first lane
        // ends with the row's sum).
        string slot = w.V();
        w.L($"s_mul_i32 {t}, {wave}, {Literal(sets * rows * 512)}");
        if (lds != 0)
        {
            w.L($"s_add_u32 {t}, {t}, {Literal(lds)}");
        }

        w.L($"v_lshlrev_b32_e32 {slot}, 2, {lane}");
        w.L($"v_add_u32_e32 {slot}, {t}, {slot}");
        for (int s = 0; s < sets; s++)
        {
            for (int i = 0; i < rows; i++)
            {
                w.L($"ds_write_b32 {slot}, {acc[s, i]}{ProductWriter.Offset(512 * (s * rows + i))}");
            }
        }

        for (int stride = lanes / 2; stride >= 1; stride /= 2)
        {
            string[,] other = new string[sets, rows];
            for (int s = 0; s < sets; s++)
            {
                for (int i = 0; i < rows; i++)
                {
                    other[s, i] = w.V();
                    w.L($"ds_read_b32 {other[s, i]}, {slot}{ProductWriter.Offset(512 * (s * rows + i) + 4 * stride)}");
                }
            }

            for (int s = 0; s < sets; s++)
            {
                for (int i = 0; i < rows; i++)
                {
                    w.L($"v_add_f32_e32 {acc[s, i]}, {acc[s, i]}, {other[s, i]}");
                    if (stride > 1)
                    {
                        w.L($"ds_write_b32 {slot}, {acc[s, i]}{ProductWriter.Offset(512 * (s * rows + i))}");
                    }
                }
            }
        }

        return acc;
    }

    // RowsProduct's blocks of four values of one weight's round (sums set `s`) with their loads issued ahead: each block's W
    // words (UnitReader.PreloadValue) and x (four values a row of x, at the run's own place) issued `ahead` blocks before its
    // decode (RowsAheadRound: all of them first), then the block's values decoded and added to the sums as RowsProduct adds
    // them (under EXEC narrowed to the valid lanes), in the same order: the same bits.
    private static void RowsBlocksAhead(IGcnText w, Temps temps, HipTypePlan plan, int rows, string[] xRows, string xOffset, UnitReader reader, int split, int ahead,
        string valid, string whole, string[,] acc, int s)
    {
        int step = 4 * split, blocks = (plan.PatternValues + step - 1) / step, issued = 0;
        var xsOf = new string[blocks][,];
        void Issue(int b)
        {
            int v0 = b * step, count = Math.Min(4, plan.PatternValues - v0);
            for (int j = 0; j < count; j++)
            {
                reader.PreloadValue(v0 + j);
            }

            var xs = new string[rows, count];
            for (int i = 0; i < rows; i++)
            {
                string near = Near(w, xOffset, 4 * v0, out int imm);
                if (count == 4)
                {
                    int first4 = temps.Quad();
                    w.L($"global_load_dwordx4 %v[{first4}:{first4 + 3}], {near}, {xRows[i]}{ProductWriter.Offset(imm)}");
                    for (int j = 0; j < 4; j++)
                    {
                        xs[i, j] = string.Create(CultureInfo.InvariantCulture, $"%v{first4 + j}");
                    }

                    continue;
                }

                for (int j = 0; j < count; j++)
                {
                    xs[i, j] = temps.Load();
                    w.L($"global_load_dword {xs[i, j]}, {near}, {xRows[i]}{ProductWriter.Offset(imm + 4 * j)}");
                }
            }

            xsOf[b] = xs;
        }

        for (int b = 0; b < blocks; b++)
        {
            for (; issued < blocks && issued <= Math.Min(blocks - 1L, (long)b + ahead); issued++)
            {
                Issue(issued);                                            // this block's loads and the next `ahead` blocks' in flight
            }

            w.Label(w.NewLabel());
            int v0 = b * step, count = Math.Min(4, plan.PatternValues - v0);
            var values = new string[count];
            for (int j = 0; j < count; j++)
            {
                values[j] = temps.Value();
                w.L($"v_mov_b32_e32 {values[j]}, {reader.Value(v0 + j)}");
            }

            w.L($"s_and_saveexec_b64 {whole}, {valid}");
            for (int i = 0; i < rows; i++)
            {
                for (int j = 0; j < count; j++)
                {
                    w.L($"v_fma_f32 {acc[s, i]}, {xsOf[b][i, j]}, {values[j]}, {acc[s, i]}");
                }
            }

            w.L($"s_mov_b64 exec, {whole}");
        }
    }

    // ---- described_addnorm -------------------------------------------------------------------------------------------

    /// <summary>The residual and norm pass's pointer arguments, then its scalars.</summary>
    internal static readonly string[] DescribedAddNormPointers = ["x", "w", "y", "tables", "residual", "sum", "gain", "normalized", "counters", "gaintables"];

    /// <summary>The residual and norm pass's scalar arguments (eps and offset as their bits; counter: its counter's index; blocks: the launch's).</summary>
    internal static readonly string[] DescribedAddNormScalars = ["m", "n", "k", "units", "rowbytes", "eps", "offset", "counter", "blocks"];

    /// <summary>
    /// The name of <paramref name="plan"/>'s residual and norm pass (its gain's type's number where the gain is kept as a
    /// type: <paramref name="gainKey"/>, 0 none; a pattern shared by <paramref name="split"/> lanes).
    /// </summary>
    internal static string DescribedAddNormName(HipTypePlan plan, int rows, int lanes, int gainKey = 0, int split = 1, bool quads = false) =>
        string.Create(CultureInfo.InvariantCulture, $"described_addnorm_{plan.NamePart}_m{rows}_l{lanes}{(gainKey != 0 ? $"_g{gainKey:x8}" : "")}{SplitSuffix(split)}{QuadsSuffix(quads)}");

    /// <summary>
    /// The residual and norm pass of <paramref name="plan"/> (Backend.StoredMatMulAddRmsNorm, few rows: m at most
    /// <paramref name="rows"/>, one launch of ⌈n / its rows a block⌉ blocks): y = x · Wᵀ as the few-row kernel of the same
    /// rows, lanes and <paramref name="split"/> computes it, sum = residual + y, then the launch's last block (GcnKernels.Finish.cs: a completion
    /// counter, the sums read past the compute units' caches) normalizes each row of sum as add_rms_norm_affine_f32 does,
    /// bit for bit: its columns' squares in its order, CUDA's BlockReduce grouping, 1 / sqrt(mean + eps), then each value
    /// times it times (gain + offset). A gain kept as a per-element type (<paramref name="gain"/>: its element read, the
    /// type's number <paramref name="gainKey"/>) is read through it in registers (ElementRead's load, then its float32 made
    /// before use; a table type's table at gaintables): the same bits as the pass over the gain's float32 values.
    /// </summary>
    internal static GcnKernelSource DescribedAddNormKernel(HipTypePlan plan, int rows, int lanes, ElementRead? gain = null, int gainKey = 0, int split = 1, bool quads = false)
    {
        if (!plan.Readable || !DescribedRows.Contains(rows) || !DescribedLanes.Contains(lanes))
        {
            throw new ArgumentException($"No described residual and norm pass of {rows} rows and {lanes} lanes for this type ({plan.Reason ?? "readable"}).");
        }

        int productLds = 4 * rows * 128 * 4;
        var w = new RowWriter(DescribedAddNormName(plan, rows, lanes, gain is null ? 0 : gainKey, split, quads), arrays: 1, extraLds: productLds + 16);
        var a = w.Arguments(DescribedAddNormPointers, DescribedAddNormScalars);
        var text = new RowText(w);
        string m = a.Scalar("m"), n = a.Scalar("n"), k = a.Scalar("k"), units = a.Scalar("units"), rowBytes = a.Scalar("rowbytes");
        string xBase = a.Pointer("x"), tables = a.Pointer("tables");
        int perWave = 64 / lanes, shift = BitOperations.Log2((uint)lanes);
        string lane = w.V(), wave = w.S(), t = w.S(), first = w.S(), column = w.V(), part = w.V(), last = w.S(), readRow = w.V();
        w.L($"v_and_b32_e32 {lane}, 63, {w.Tid}");
        w.L($"v_readfirstlane_b32 {t}, {w.Tid}");
        w.L($"s_lshr_b32 {wave}, {t}, 6");
        w.L($"s_mul_i32 {first}, s4, {4 * perWave}");
        w.L($"s_mul_i32 {t}, {wave}, {perWave}");
        w.L($"s_add_u32 {first}, {first}, {t}                       ; the wave's first row of W");
        w.L($"v_lshrrev_b32_e32 {column}, {shift}, {lane}");
        w.L($"v_add_u32_e32 {column}, {first}, {column}               ; the lane's row of W (y's column)");
        w.L($"v_and_b32_e32 {part}, {lanes - 1}, {lane}               ; the lane's place among its row's lanes");
        w.L($"s_sub_u32 {last}, {n}, 1");
        w.L($"v_min_u32_e32 {readRow}, {last}, {column}               ; a row past n reads the last (and is not stored)");
        string lastX = w.S();
        w.L($"s_sub_u32 {lastX}, {m}, 1");
        string[] xRows = new string[rows];
        for (int i = 0; i < rows; i++)
        {
            string r = w.S();
            w.L($"s_min_u32 {r}, {i}, {lastX}");
            xRows[i] = w.Base(xBase, w.Product64(r, k));
        }

        string rowOffset = w.V();
        w.L($"v_mul_lo_u32 {rowOffset}, {readRow}, {rowBytes}");
        var acc = RowsProduct(text, plan, rows, lanes, [a.Pointer("w")], tables, xRows, rowOffset, units, part, lane, wave, w.ExtraLdsBase, split, quads: quads);

        // The row's first lane stores y and sum = residual + y, the rows of W below n and of x below m.
        string stores = w.SPair(), inRange = w.SPair(), saved = w.SPair(), columnBytes = w.V();
        w.L($"v_cmp_eq_u32_e64 {stores}, 0, {part}");
        w.L($"v_cmp_gt_u32_e64 {inRange}, {n}, {column}");
        w.L($"s_and_b64 {stores}, {stores}, {inRange}");
        w.L($"s_and_saveexec_b64 {saved}, {stores}");
        w.L($"s_cbranch_execz .Lstored");
        w.L($"v_lshlrev_b32_e32 {columnBytes}, 2, {column}");
        for (int i = 0; i < rows; i++)
        {
            string r = w.S(), held = w.V(), added = w.V();
            w.L($"s_mov_b32 {r}, {i}");
            w.L($"s_cmp_ge_u32 {r}, {m}");
            w.L($"s_cbranch_scc1 .Lstored");
            int bytes = w.Product64(r, n);
            string yRow = w.Base(a.Pointer("y"), bytes), residualRow = w.Base(a.Pointer("residual"), bytes), sumRow = w.Base(a.Pointer("sum"), bytes);
            w.L($"global_store_dword {columnBytes}, {acc[0, i]}, {yRow}");
            w.L($"global_load_dword {held}, {columnBytes}, {residualRow}");
            w.L($"v_add_f32_e32 {added}, {held}, {acc[0, i]}              ; sum = residual + y, as add_rms_norm_affine_f32 adds them");
            w.L($"global_store_dword {columnBytes}, {added}, {sumRow}");
        }

        w.Label(".Lstored");
        w.L($"s_or_b64 exec, exec, {saved}");

        // The last block: each row of sum normalized as add_rms_norm_affine_f32 normalizes it.
        BlockArrive(w, a.Pointer("counters"), a.Scalar("counter"), a.Scalar("blocks"), ".Lnormalized", w.ExtraLdsBase + productLds);
        string rc = w.ReciprocalOf(n), gainPointer = a.Pointer("gain");
        for (int i = 0; i < rows; i++)
        {
            string r = w.S();
            w.L($"s_mov_b32 {r}, {i}");
            w.L($"s_cmp_ge_u32 {r}, {m}");
            w.L($"s_cbranch_scc1 .Lnormalized");
            w.L($"s_mov_b32 {w.Row}, {r}");
            int offset = w.RowOffset(n);
            string sb = w.Base(a.Pointer("sum"), offset), nb = w.Base(a.Pointer("normalized"), offset), sumOfSquares = w.V(), scale = w.V();
            var ss = w.Vs();
            var gs = w.Vs();
            var ys = w.Vs();
            w.L($"v_mov_b32_e32 {sumOfSquares}, 0");
            w.Columns(n,
                e => $"global_load_dword {ss[e.K]}, {e.Off}, {sb}{e.Imm} scope:SCOPE_DEV",
                e => $"v_fma_f32 {sumOfSquares}, {ss[e.K]}, {ss[e.K]}, {sumOfSquares}");
            w.ReduceAdd(sumOfSquares);                                       // CUDA's BlockReduce order, as add_rms_norm_affine_f32's
            w.L($"v_mul_f32_e32 {scale}, {sumOfSquares}, {rc}");
            w.L($"v_add_f32_e32 {scale}, {a.Scalar("eps")}, {scale}");
            w.L($"v_rsq_f32_e32 {scale}, {scale}");
            string Normalize(RowWriter.Element e) => $"""
                v_add_f32_e32 {gs[e.K]}, {a.Scalar("offset")}, {gs[e.K]}
                v_mul_f32_e32 {ys[e.K]}, {ss[e.K]}, {scale}
                v_mul_f32_e32 {ys[e.K]}, {ys[e.K]}, {gs[e.K]}
                global_store_dword {e.Off}, {ys[e.K]}, {nb}{e.Imm}
                """;
            if (gain is null)
            {
                w.Columns(n,
                    e => $"""
                        global_load_dword {ss[e.K]}, {e.Off}, {sb}{e.Imm} scope:SCOPE_DEV
                        global_load_dword {gs[e.K]}, {e.Off}, {gainPointer}{e.Imm}
                        """,
                    Normalize);
            }
            else
            {
                var shifts = w.Vs();
                string address = w.V();
                w.Columns(n,
                    e => $"global_load_dword {ss[e.K]}, {e.Off}, {sb}{e.Imm} scope:SCOPE_DEV\n" + gain.Load(gs[e.K], shifts[e.K], address, e.Column!, gainPointer),
                    e => gain.Make(gs[e.K], shifts[e.K], gain.Table ? a.Pointer("gaintables") : null) + Normalize(e),
                    columns: true);
            }
        }

        w.Label(".Lnormalized");
        w.L($"s_endpgm");
        return w.Source();
    }

    // ---- described_experts -------------------------------------------------------------------------------------------

    /// <summary>The first byte of the experts kernels' table of each expert's weights (its gate and up for a pair).</summary>
    internal const int DescribedExpertTable = 56;

    /// <summary>
    /// The stored experts' kernels' arguments: x, offsets (int32 words, RouteTopK's), y (hidden for a pair), the type's
    /// tables; first (the launch's first expert), experts (the launch's), k, n, the patterns a row holds, a row's bytes; then
    /// each of ExpertsPerLaunch experts' weight (a pair's gate then up) from DescribedExpertTable on.
    /// </summary>
    internal static IReadOnlyList<GcnArgument> DescribedExpertArguments(bool pair)
    {
        var list = new List<GcnArgument>
        {
            GcnArgument.Buffer(0, "x"), GcnArgument.Buffer(8, "offsets"), GcnArgument.Buffer(16, "y"), GcnArgument.Buffer(24, "tables"),
            GcnArgument.Value(32, 4, "first"), GcnArgument.Value(36, 4, "experts"), GcnArgument.Value(40, 4, "k"), GcnArgument.Value(44, 4, "n"),
            GcnArgument.Value(48, 4, "units"), GcnArgument.Value(52, 4, "rowbytes"),
        };
        int slot = pair ? 16 : 8;
        for (int j = 0; j < ExpertsPerLaunch; j++)
        {
            list.Add(GcnArgument.Buffer(DescribedExpertTable + slot * j, string.Create(CultureInfo.InvariantCulture, $"w{j}")));
            if (pair)
            {
                list.Add(GcnArgument.Buffer(DescribedExpertTable + slot * j + 8, string.Create(CultureInfo.InvariantCulture, $"u{j}")));
            }
        }

        return [.. list];
    }

    /// <summary>The name of <paramref name="plan"/>'s stored experts' kernel (a pair's of activation <paramref name="activation"/>, else −1; a pattern shared by <paramref name="split"/> lanes).</summary>
    internal static string DescribedExpertsName(HipTypePlan plan, int rows, int lanes, int activation, int split = 1, bool quads = false) => string.Create(CultureInfo.InvariantCulture,
        $"described_experts{(activation >= 0 ? $"_gated{activation}" : "")}_{plan.NamePart}_m{rows}_l{lanes}{SplitSuffix(split)}{QuadsSuffix(quads)}");

    /// <summary>
    /// The products of a mixture's experts kept as <paramref name="plan"/>'s type over rows grouped by expert (the
    /// launch's experts in grid z, each block one expert's: its weight's addresses read from the arguments' table, its rows
    /// offsets[e] to offsets[e + 1]; grid y the expert's groups of <paramref name="rows"/> rows, a group past its rows
    /// ending at once): the group's rows through the few-row kernel's body (each output the few-row kernel's of the same
    /// rows, lanes and <paramref name="split"/> over just those rows, bit for bit), a pair's both weights and act(gate) · up as GatedActivation computes it
    /// (<paramref name="activation"/> 0 to 3; −1 the product alone).
    /// </summary>
    internal static GcnKernelSource DescribedExpertsKernel(HipTypePlan plan, int rows, int lanes, int activation, int split = 1, bool quads = false)
    {
        if (!plan.Readable || !DescribedRows.Contains(rows) || !DescribedLanes.Contains(lanes) || activation is < -1 or > 3)
        {
            throw new ArgumentException($"No described experts kernel of {rows} rows and {lanes} lanes for this type ({plan.Reason ?? "readable"}).");
        }

        bool pair = activation >= 0;
        int sets = pair ? 2 : 1, slot = pair ? 16 : 8;
        var w = new ProductWriter(DescribedExpertsName(plan, rows, lanes, activation, split, quads));
        w.Head(DescribedExpertArguments(pair), DescribedThreads, lds: 4 * sets * rows * 128 * 4, workgroupIds: 3, loadDwords: DescribedExpertTable / 4);
        string k = w.Scalar("k"), n = w.Scalar("n"), units = w.Scalar("units"), rowBytes = w.Scalar("rowbytes");
        string xBase = w.Pointer("x"), yBase = w.Pointer("y"), tables = w.Pointer("tables");
        var activationText = new System.Text.StringBuilder();
        string g = "", up = "", h = "";
        if (pair)
        {
            (g, up, h) = GatedText(w, activation, activationText);
        }

        // The block's expert: its weights' addresses from the table, its rows from the offsets.
        string expert = w.S(), at = w.S();
        int pointers = w.SRange(slot / 4);
        w.L($"s_add_u32 {expert}, {w.Scalar("first")}, {w.GroupZ}");
        w.L($"s_mul_i32 {at}, {w.GroupZ}, {slot}");
        w.L($"s_add_u32 {at}, {at}, {Literal(DescribedExpertTable)}");
        w.L($"s_load_dwordx{slot / 4} %s[{pointers}:{pointers + slot / 4 - 1}], {w.Kernarg}, {at}      ; the expert's weights");
        string[] weights = [.. Enumerable.Range(0, sets).Select(s => string.Create(CultureInfo.InvariantCulture, $"%s[{pointers + 2 * s}:{pointers + 2 * s + 1}]"))];
        string offsetsAt = w.Offset64(w.Pointer("offsets"), expert), rowFirst = w.S(), rowEnd = w.S(), lastRow = w.S();
        w.L($"s_load_dword {rowFirst}, {offsetsAt}, 0x0");
        w.L($"s_load_dword {rowEnd}, {offsetsAt}, 0x4");
        w.L($"s_sub_u32 {lastRow}, {rowEnd}, 1");

        // The block's group of the expert's rows; a group past them ends here (no branch spans the kernel's code).
        string group = w.S(), go = w.NewLabel();
        w.L($"s_mul_i32 {group}, {w.GroupY}, {rows}");
        w.L($"s_add_u32 {group}, {group}, {rowFirst}");
        w.L($"s_cmp_lt_u32 {group}, {rowEnd}");
        w.L($"s_cbranch_scc1 {go}");
        w.L($"s_endpgm");
        w.Label(go);

        int perWave = 64 / lanes, shift = BitOperations.Log2((uint)lanes);
        string lane = w.V(), wave = w.S(), t = w.S(), first = w.S(), column = w.V(), part = w.V(), last = w.S(), readRow = w.V(), columnBytes = w.V();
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
        w.L($"v_lshlrev_b32_e32 {columnBytes}, 2, {column}");
        string rowOffset = w.V();
        w.L($"v_mul_lo_u32 {rowOffset}, {readRow}, {rowBytes}");

        // The group's rows (rows past the expert's last read its last and are not stored).
        string[] xRows = new string[rows];
        for (int i = 0; i < rows; i++)
        {
            string r = w.S();
            w.L($"s_add_u32 {r}, {group}, {i}");
            w.L($"s_min_u32 {r}, {r}, {lastRow}");
            xRows[i] = w.Strided(xBase, r, k);
        }

        var acc = RowsProduct(new ProductText(w), plan, rows, lanes, weights, tables, xRows, rowOffset, units, part, lane, wave, 0, split, quads: quads);
        string stores = w.SPair(), inRange = w.SPair(), saved = w.SPair(), skip = w.NewLabel();
        w.L($"v_cmp_eq_u32_e64 {stores}, 0, {part}");
        w.L($"v_cmp_gt_u32_e64 {inRange}, {n}, {column}");
        w.L($"s_and_b64 {stores}, {stores}, {inRange}");
        w.L($"s_and_saveexec_b64 {saved}, {stores}");
        w.L($"s_cbranch_execz {skip}");
        for (int i = 0; i < rows; i++)
        {
            string r = w.S();
            w.L($"s_add_u32 {r}, {group}, {i}");
            w.L($"s_cmp_ge_u32 {r}, {rowEnd}");
            w.L($"s_cbranch_scc1 {skip}");
            string yRow = w.Strided(yBase, r, n);
            if (pair)
            {
                w.L($"v_mov_b32_e32 {g}, {acc[0, i]}");
                w.L($"v_mov_b32_e32 {up}, {acc[1, i]}");
                w.Lines(activationText);
                w.L($"global_store_dword {columnBytes}, {h}, {yRow}");
            }
            else
            {
                w.L($"global_store_dword {columnBytes}, {acc[0, i]}, {yRow}");
            }
        }

        w.Label(skip);
        w.L($"s_or_b64 exec, exec, {saved}");
        w.L($"s_endpgm");
        return w.Source();
    }

    // ---- described_gradient ------------------------------------------------------------------------------------------

    /// <summary>The stored gradient's arguments: dy, w, dx, the type's tables; m, n, k, the patterns a row of W holds, its bytes.</summary>
    internal static readonly GcnArgument[] DescribedGradientArguments =
    [
        GcnArgument.Buffer(0, "dy"), GcnArgument.Buffer(8, "w"), GcnArgument.Buffer(16, "dx"), GcnArgument.Buffer(24, "tables"),
        GcnArgument.Value(32, 4, "m"), GcnArgument.Value(36, 4, "n"), GcnArgument.Value(40, 4, "k"), GcnArgument.Value(44, 4, "units"),
        GcnArgument.Value(48, 4, "rowbytes"),
    ];

    /// <summary>Lanes a stored gradient's block takes (one wave), each a pattern of W's columns.</summary>
    internal const int DescribedGradientLanes = 64;

    /// <summary>The values of a pattern a stored gradient's lane takes (a chunk: grid y numbers them), its pattern's all where it holds fewer or not a whole number of them.</summary>
    internal static int DescribedGradientChunk(HipTypePlan plan) => plan.PatternValues % 8 == 0 ? 8 : plan.PatternValues;

    /// <summary>The name of <paramref name="plan"/>'s stored gradient of <paramref name="rows"/> rows of dy a launch.</summary>
    internal static string DescribedGradientName(HipTypePlan plan, int rows) => string.Create(CultureInfo.InvariantCulture, $"described_gradient_{plan.NamePart}_m{rows}");

    /// <summary>
    /// The input's gradient through a weight kept as <paramref name="plan"/>'s type (Backend.StoredGradient): dx [m, k] +=
    /// dy [m, n] · W, W [n, k] as stored, read by its description in registers. A lane takes one chunk of one pattern of W's
    /// columns (grid x the patterns, 64 a block of one wave; grid y the pattern's chunk, one code path each, taken by a
    /// uniform branch; grid z the groups of <paramref name="rows"/> rows of dy), holds dx's values of those columns for its
    /// rows, and adds each row of W's terms in W's row order, one fused multiply-add a term (dy's value read by the scalar
    /// unit): each output's sum in the CPU's order, whatever the grid.
    /// </summary>
    internal static GcnKernelSource DescribedGradientKernel(HipTypePlan plan, int rows)
    {
        if (!plan.Readable || !DescribedRows.Contains(rows))
        {
            throw new ArgumentException($"No described gradient of {rows} rows for this type ({plan.Reason ?? "readable"}).");
        }

        int chunk = DescribedGradientChunk(plan), chunks = plan.PatternValues / chunk;
        var w = new ProductWriter(DescribedGradientName(plan, rows));
        w.Head(DescribedGradientArguments, DescribedGradientLanes, workgroupIds: 3);
        var text = new ProductText(w);
        var temps = new Temps(text);
        string m = w.Scalar("m"), n = w.Scalar("n"), k = w.Scalar("k"), units = w.Scalar("units"), rowBytes = w.Scalar("rowbytes");
        string dyBase = w.Pointer("dy"), weights = w.Pointer("w"), dxBase = w.Pointer("dx"), tables = w.Pointer("tables");

        // The lane's pattern (clamped into the row for its reads), its chunk's first column, dy's and dx's rows.
        string p = w.V(), t = w.S(), lastUnit = w.S(), pattern = w.V(), patternOffset = w.V(), column = w.V(), columnBytes = w.V();
        w.L($"s_lshl_b32 {t}, {w.GroupX}, 6");
        w.L($"v_add_u32_e32 {p}, {t}, {w.Tid}                         ; the lane's pattern of W's columns");
        w.L($"s_sub_u32 {lastUnit}, {units}, 1");
        w.L($"v_min_u32_e32 {pattern}, {lastUnit}, {p}");
        w.L($"v_mul_u32_u24_e32 {patternOffset}, {Literal(plan.PatternBytes)}, {pattern}");
        w.L($"s_mul_i32 {t}, {w.GroupY}, {chunk}");
        w.L($"v_mul_u32_u24_e32 {column}, {Literal(plan.PatternValues)}, {pattern}");
        w.L($"v_add_u32_e32 {column}, {t}, {column}                     ; the chunk's first column of dx");
        w.L($"v_lshlrev_b32_e32 {columnBytes}, 2, {column}");
        string rg = w.S(), lastRow = w.S();
        w.L($"s_mul_i32 {rg}, {w.GroupZ}, {rows}");
        w.L($"s_sub_u32 {lastRow}, {m}, 1");
        string[] dyRows = new string[rows], dxRows = new string[rows];
        for (int i = 0; i < rows; i++)
        {
            string r = w.S();
            w.L($"s_add_u32 {r}, {rg}, {i}");
            w.L($"s_min_u32 {r}, {r}, {lastRow}");
            dyRows[i] = w.Strided(dyBase, r, n);
            dxRows[i] = w.Strided(dxBase, r, k);
        }

        // dx's values of the lane's columns for each row, the sums' starts.
        var acc = new string[rows, chunk];
        for (int i = 0; i < rows; i++)
        {
            for (int c = 0; c < chunk; c++)
            {
                acc[i, c] = w.V();
                w.L($"global_load_dword {acc[i, c]}, {Near(text, columnBytes, 4 * c, out int imm)}, {dxRows[i]}{ProductWriter.Offset(imm)}");
            }
        }

        // The chunk's code path, then W's rows in order: each row's chunk decoded, its terms added.
        for (int c = 0; c < chunks; c++)
        {
            if (c < chunks - 1)
            {
                w.L($"s_cmp_eq_u32 {w.GroupY}, {c}");
                w.L($"s_cbranch_scc0 {string.Create(CultureInfo.InvariantCulture, $".Lchunk{c + 1}")}");
            }

            string j = w.S(), head = w.NewLabel(), end = w.NewLabel();
            w.L($"s_mov_b32 {j}, 0");
            w.Label(head);
            w.L($"s_cmp_ge_u32 {j}, {n}");
            w.L($"s_cbranch_scc1 {end}");
            string rowStart = w.S(), unitStart = w.V(), offset = w.V(), jBytes = w.S();
            w.L($"s_mul_i32 {rowStart}, {j}, {rowBytes}");
            w.L($"v_mov_b32_e32 {unitStart}, {rowStart}");
            w.L($"v_add_u32_e32 {offset}, {rowStart}, {patternOffset}         ; the pattern's first byte in W's row j");
            w.L($"s_lshl_b32 {jBytes}, {j}, 2");
            string[] dys = new string[rows];
            for (int i = 0; i < rows; i++)
            {
                dys[i] = w.S();
                w.L($"s_load_dword {dys[i]}, {dyRows[i]}, {jBytes}                ; dy[i, j]");
            }

            var reader = new UnitReader(text, temps, plan, weights, tables, offset, unitStart);
            for (int v = 0; v < chunk; v++)
            {
                if (v % 4 == 0)
                {
                    w.Label(w.NewLabel());
                }

                string value = reader.Value(c * chunk + v);
                for (int i = 0; i < rows; i++)
                {
                    w.L($"v_fma_f32 {acc[i, v]}, {dys[i]}, {value}, {acc[i, v]}");
                }
            }

            w.L($"s_add_u32 {j}, {j}, 1");
            w.L($"s_branch {head}");
            w.Label(end);
            w.L($"s_branch .Lstore");
            if (c < chunks - 1)
            {
                w.Label(string.Create(CultureInfo.InvariantCulture, $".Lchunk{c + 1}"));
            }
        }

        // The lanes of the row's patterns store their columns for the rows of dy below m.
        w.Label(".Lstore");
        string saved = w.SPair();
        w.L($"v_cmp_gt_u32_e32 vcc, {units}, {p}");
        w.L($"s_and_saveexec_b64 {saved}, vcc");
        w.L($"s_cbranch_execz .Ldone");
        for (int i = 0; i < rows; i++)
        {
            string r = w.S();
            w.L($"s_add_u32 {r}, {rg}, {i}");
            w.L($"s_cmp_ge_u32 {r}, {m}");
            w.L($"s_cbranch_scc1 .Ldone");
            for (int c = 0; c < chunk; c++)
            {
                w.L($"global_store_dword {Near(text, columnBytes, 4 * c, out int imm)}, {acc[i, c]}, {dxRows[i]}{ProductWriter.Offset(imm)}");
            }
        }

        w.Label(".Ldone");
        w.L($"s_or_b64 exec, exec, {saved}");
        w.L($"s_endpgm");
        return w.Source();
    }

    // ---- described_tile ---------------------------------------------------------------------------------------------

    /// <summary>The tiled kernel of <paramref name="plan"/> (see the file's header).</summary>
    internal static GcnKernelSource DescribedTileKernel(HipTypePlan plan)
    {
        if (!plan.Readable || !DescribedTiles(plan))
        {
            throw new ArgumentException($"No described_tile kernel for this type ({plan.Reason ?? $"patterns of {plan.PatternValues} values"}).");
        }

        const int Tile = DescribedTile, Depth = DescribedDepth, WBytes = Depth * Tile * 4;
        var w = new ProductWriter(DescribedTileName(plan));
        w.Head(DescribedArguments, DescribedThreads, lds: 2 * WBytes, workgroupIds: 2);
        string m = w.Scalar("m"), n = w.Scalar("n"), k = w.Scalar("k"), rowBytes = w.Scalar("rowbytes");
        string xBase = w.Pointer("x"), weights = w.Pointer("w"), yBase = w.Pointer("y"), tables = w.Pointer("tables");
        string row0 = w.S(), col0 = w.S(), wave = w.S(), t = w.S();
        w.L($"s_lshl_b32 {row0}, {w.GroupY}, 6                ; the tile's first row of x and of W");
        w.L($"s_lshl_b32 {col0}, {w.GroupX}, 6");
        w.L($"v_readfirstlane_b32 {t}, {w.Tid}");
        w.L($"s_lshr_b32 {wave}, {t}, 6");

        // The decoding wave's row of W (clamped into W) and its first byte; the readers' x places.
        string lane = w.V(), wRow = w.V(), lastW = w.S(), wOffset = w.V();
        w.L($"v_and_b32_e32 {lane}, 63, {w.Tid}");
        w.L($"s_sub_u32 {lastW}, {n}, 1");
        w.L($"v_add_u32_e32 {wRow}, {col0}, {lane}");
        w.L($"v_min_u32_e32 {wRow}, {lastW}, {wRow}");
        w.L($"v_mul_lo_u32 {wOffset}, {wRow}, {rowBytes}");
        string wSlot = w.V();
        w.L($"v_lshlrev_b32_e32 {wSlot}, 2, {lane}                   ; W's LDS place: [kk][row]");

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

        // A step's patterns: a pattern's chunk (chunks a pattern) or the patterns a step takes (each).
        int chunks = Math.Max(1, plan.PatternValues / Depth), per = Math.Max(1, Depth / plan.PatternValues);
        string k0 = w.S(), chunk = w.S(), unit = w.S(), lastX = w.S(), one = w.S();
        w.L($"s_sub_u32 {lastX}, {m}, 1");
        w.L($"s_mov_b32 {k0}, 0");
        w.L($"s_mov_b32 {unit}, 0                                    ; the step's (first) pattern of the row");
        w.L($"s_mov_b32 {chunk}, 0                                   ; and its chunk of 32 values");
        w.Label(".Lstep");
        w.L($"s_cmp_ge_u32 {k0}, {k}");
        w.L($"s_cbranch_scc1 .Lstore");
        w.L($"s_cmp_eq_u32 {wave}, 0");
        w.L($"s_cbranch_scc0 .Lx");

        // The first wave: the step's 32 values of the lane's row of W into LDS.
        string unitBytes = w.S(), offset = w.V();
        var tileText = new ProductText(w);
        var tileTemps = new Temps(tileText);
        w.L($"s_mul_i32 {unitBytes}, {unit}, {Literal(plan.PatternBytes)}");
        w.L($"v_add_u32_e32 {offset}, {unitBytes}, {wOffset}            ; the step's first pattern's first byte");
        for (int c = 0; c < chunks; c++)
        {
            if (chunks > 1 && c < chunks - 1)
            {
                w.L($"s_cmp_eq_u32 {chunk}, {c}");
                w.L($"s_cbranch_scc0 {string.Create(CultureInfo.InvariantCulture, $".Lchunk{c + 1}")}");
            }

            for (int i = 0; i < per; i++)
            {
                string at = offset;
                if (i > 0)
                {
                    at = w.V();
                    w.L($"v_add_u32_e32 {at}, {Literal(i * plan.PatternBytes)}, {offset}");
                }

                var reader = new UnitReader(tileText, tileTemps, plan, weights, tables, at, wOffset);
                int from = chunks > 1 ? c * Depth : 0, count = chunks > 1 ? Depth : plan.PatternValues;
                for (int v = from; v < from + count; v++)
                {
                    if ((v - from) % 8 == 0)
                    {
                        w.Label(w.NewLabel());                            // a block of eight values: its loads' registers reused by the next
                    }

                    int kk = i * plan.PatternValues + v - from;
                    w.L($"ds_write_b32 {wSlot}, {reader.Value(v)}{ProductWriter.Offset(kk * Tile * 4)}");
                }
            }

            w.L($"s_branch .Lread");
            if (chunks > 1 && c < chunks - 1)
            {
                w.Label(string.Create(CultureInfo.InvariantCulture, $".Lchunk{c + 1}"));
            }
        }

        // The other three waves: x's 64 rows of the step (rows past m read row m - 1) into LDS: [kk][row].
        w.Label(".Lx");
        string e = w.V(), xRow = w.V(), kk2 = w.V(), xAt = w.V(), xValue = w.V(), xSlot = w.V(), savedX = w.SPair();
        w.L($"v_subrev_u32_e32 {e}, 64, {w.Tid}                    ; this thread's place among the 192 readers");
        w.Label(".Lxload");
        w.L($"v_cmp_gt_u32_e32 vcc, {Literal(Tile * Depth)}, {e}");
        w.L($"s_and_saveexec_b64 {savedX}, vcc");
        w.L($"s_cbranch_execz .Lxdone");
        w.L($"v_lshrrev_b32_e32 {xRow}, 5, {e}");
        w.L($"v_and_b32_e32 {kk2}, 31, {e}");
        w.L($"v_add_u32_e32 {xRow}, {row0}, {xRow}");
        w.L($"v_min_u32_e32 {xRow}, {lastX}, {xRow}");
        w.L($"v_mul_lo_u32 {xAt}, {xRow}, {k}");
        w.L($"v_add_u32_e32 {xAt}, {k0}, {xAt}");
        w.L($"v_add_u32_e32 {xAt}, {xAt}, {kk2}");
        w.L($"v_lshlrev_b32_e32 {xAt}, 2, {xAt}");
        w.L($"global_load_dword {xValue}, {xAt}, {xBase}");
        w.L($"v_lshlrev_b32_e32 {xSlot}, 6, {kk2}                   ; [kk][row]: kk · 64 + row");
        w.L($"v_lshrrev_b32_e32 {xRow}, 5, {e}");
        w.L($"v_add_u32_e32 {xSlot}, {xSlot}, {xRow}");
        w.L($"v_lshlrev_b32_e32 {xSlot}, 2, {xSlot}");
        w.L($"ds_write_b32 {xSlot}, {xValue}{ProductWriter.Offset(WBytes)}");
        w.L($"s_or_b64 exec, exec, {savedX}");
        w.L($"v_add_u32_e32 {e}, {Literal(DescribedThreads - 64)}, {e}");
        w.L($"s_branch .Lxload");
        w.Label(".Lxdone");
        w.L($"s_or_b64 exec, exec, {savedX}");

        // Every thread: its 4 × 4 outputs' products of the step's 32 values, in k's order.
        w.Label(".Lread");
        w.L($"s_barrier");
        for (int group = 0; group < Depth / 4; group++)
        {
            w.Label(string.Create(CultureInfo.InvariantCulture, $".Lk{group}"));
            int[] ra = new int[4], rb = new int[4];
            for (int q = 0; q < 4; q++)
            {
                int kk = 4 * group + q;
                ra[q] = w.Range(4);
                rb[q] = w.Range(4);
                w.L($"ds_read_b128 %v[{ra[q]}:{ra[q] + 3}], {aRead}{ProductWriter.Offset(WBytes + Tile * 4 * kk)}");
                w.L($"ds_read_b128 %v[{rb[q]}:{rb[q] + 3}], {bRead}{ProductWriter.Offset(Tile * 4 * kk)}");
            }

            for (int q = 0; q < 4; q++)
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
            w.L($"s_add_u32 {unit}, {unit}, {per}");
        }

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

    // ---- described_gather -------------------------------------------------------------------------------------------

    /// <summary>The described gather's arguments: the table, the indices (int32 words), y, the type's tables; the rows gathered, the patterns a row holds, a row's bytes, the table's last row, the work-items.</summary>
    internal static readonly GcnArgument[] DescribedGatherArguments =
    [
        GcnArgument.Buffer(0, "table"), GcnArgument.Buffer(8, "indices"), GcnArgument.Buffer(16, "y"), GcnArgument.Buffer(24, "tables"),
        GcnArgument.Value(32, 4, "count"), GcnArgument.Value(36, 4, "patterns"), GcnArgument.Value(40, 4, "rowbytes"), GcnArgument.Value(44, 4, "last"),
        GcnArgument.Value(48, 4, "items"),
    ];

    /// <summary>The name of <paramref name="plan"/>'s gather.</summary>
    internal static string DescribedGatherName(HipTypePlan plan) => string.Create(CultureInfo.InvariantCulture, $"described_gather_{plan.NamePart}");

    /// <summary>
    /// y[i, :] = the table's row indices[i] (int32 words), decoded: a work-item a pattern of a gathered row (no loop: the
    /// lanes past the work-items left out), its values written as the plan reads them; an index outside the table gives a
    /// row of zeros (the CPU's, gather_f32's), its pattern read from the table's first row.
    /// </summary>
    internal static GcnKernelSource DescribedGatherKernel(HipTypePlan plan)
    {
        if (!plan.Readable)
        {
            throw new ArgumentException($"No described_gather kernel for this type ({plan.Reason}).");
        }

        var w = new ProductWriter(DescribedGatherName(plan));
        w.Head(DescribedGatherArguments, DescribedThreads);
        string patterns = w.Scalar("patterns"), rowBytes = w.Scalar("rowbytes"), last = w.Scalar("last"), items = w.Scalar("items");
        string table = w.Pointer("table"), indices = w.Pointer("indices"), yBase = w.Pointer("y"), tables = w.Pointer("tables");
        string item = w.V(), t = w.S(), saved = w.SPair();
        w.L($"s_lshl_b32 {t}, {w.GroupX}, 8");
        w.L($"v_add_u32_e32 {item}, {t}, {w.Tid}                   ; the work-item's pattern of a gathered row");
        w.L($"v_cmp_gt_u32_e32 vcc, {items}, {item}");
        w.L($"s_and_saveexec_b64 {saved}, vcc");
        w.L($"s_cbranch_execz .Ldone");
        var (row, pattern) = w.DivMod(item, patterns, w.Reciprocal(patterns));
        string at = w.V(), id = w.V();
        w.L($"v_lshlrev_b32_e32 {at}, 2, {row}");
        w.L($"global_load_dword {id}, {at}, {indices}");
        string inside = w.SPair();
        w.L($"v_cmp_ge_u32_e64 {inside}, {last}, {id}               ; an index in the table (a negative one is past it unsigned)");
        w.L($"v_cndmask_b32_e64 {id}, 0, {id}, {inside}             ; else its zeros, the first row read");
        string rowStart = w.V(), offset = w.V(), part = w.V(), bytesOf = w.S();
        w.L($"v_mul_lo_u32 {rowStart}, {id}, {rowBytes}");
        w.L($"v_mul_u32_u24_e32 {part}, {Literal(plan.PatternBytes)}, {pattern}");
        w.L($"v_add_u32_e32 {offset}, {rowStart}, {part}            ; the pattern's first byte in the table");
        string yOffset = w.V();
        w.L($"s_mov_b32 {bytesOf}, {Literal(4 * plan.PatternValues)}");
        w.L($"v_mul_lo_u32 {yOffset}, {item}, {bytesOf}             ; y[row, pattern's first value]: item · its values · 4");
        var text = new ProductText(w);
        var temps = new Temps(text);
        var reader = new UnitReader(text, temps, plan, table, tables, offset, rowStart);
        for (int v = 0; v < plan.PatternValues; v++)
        {
            if (v % 8 == 0)
            {
                w.Label(w.NewLabel());
            }

            string value = reader.Value(v), stored = temps.Alu();
            w.L($"v_cndmask_b32_e64 {stored}, 0, {value}, {inside}");
            w.L($"global_store_dword {Near(text, yOffset, 4 * v, out int imm)}, {stored}, {yBase}{ProductWriter.Offset(imm)}");
        }

        w.Label(".Ldone");
        w.L($"s_or_b64 exec, exec, {saved}");
        w.L($"s_endpgm");
        return w.Source();
    }

    // The gated activation's text (PointwiseWriter.Gated, act(gate) · up into its third register) written into `text`, its
    // held constants into the kernel at once: the pointwise writer's registers are the product writer's next ones, kept
    // from its later ones (its counts after the text reserved in the product writer), so no register of the two is the
    // other's whatever either numbers; the gate's, the up's and the result's registers.
    private static (string Gate, string Up, string Result) GatedText(ProductWriter w, int activation, System.Text.StringBuilder text)
    {
        string g = w.V(), up = w.V(), h = w.V();
        int vector = w.Range(0), scalar = w.SRange(0);
        var p = new PointwiseWriter(firstVector: vector, firstScalar: scalar);
        p.Into(text);
        p.Gated(h, g, up, activation);
        w.Lines(p.Held);
        w.Range(p.Range(0) - vector);
        string mask = p.Mask();                                            // the scalar after the writer's last (a pair: its first)
        w.SRange(int.Parse(mask.AsSpan(3, mask.IndexOf(':', StringComparison.Ordinal) - 3), CultureInfo.InvariantCulture) - scalar);
        return (g, up, h);
    }

    // A literal operand: an inline constant where it is one (0 to 64), else its 32 bits.
    private static string Literal(int value) => value is >= 0 and <= 64
        ? value.ToString(CultureInfo.InvariantCulture)
        : string.Create(CultureInfo.InvariantCulture, $"0x{(uint)value:x}");

    // A float's bits as a literal operand.
    // An int32 constant: inline where it is one (-16 to 64), else its 32 bits as a literal.
    private static string IntegerLiteral(int value) => value is >= -16 and <= 64
        ? value.ToString(CultureInfo.InvariantCulture)
        : string.Create(CultureInfo.InvariantCulture, $"0x{(uint)value:x}");

    private static string FloatLiteral(float value) => string.Create(CultureInfo.InvariantCulture, $"0x{BitConverter.SingleToUInt32Bits(value):x}");

    // A register holding `offset` plus the part of `bytes` past what an instruction's immediate offset takes (below 2048
    // on every family), and that immediate.
    private static string Near(IGcnText w, string offset, int bytes, out int immediate)
    {
        const int Most = 2048;
        immediate = bytes % Most;
        if (bytes < Most)
        {
            return offset;
        }

        string moved = w.V();
        w.L($"v_add_u32_e32 {moved}, {Literal(bytes - immediate)}, {offset}");
        return moved;
    }

    /// <summary>What the described kernels' shared parts write through: either writer's registers, lines and labels.</summary>
    private interface IGcnText
    {
        /// <summary>A fresh vector register.</summary>
        string V();

        /// <summary>A fresh scalar register.</summary>
        string S();

        /// <summary>A fresh aligned pair of scalar registers.</summary>
        string SPair();

        /// <summary>The first of <paramref name="count"/> fresh adjacent vector registers.</summary>
        int Range(int count);

        /// <summary>An instruction line (or several).</summary>
        void L(FormattableString line);

        /// <summary>A label.</summary>
        void Label(string label);

        /// <summary>A fresh label.</summary>
        string NewLabel();
    }

    // The product writer's text.
    private sealed class ProductText(ProductWriter w) : IGcnText
    {
        public string V() => w.V();

        public string S() => w.S();

        public string SPair() => w.SPair();

        public int Range(int count) => w.Range(count);

        public void L(FormattableString line) => w.L(line);

        public void Label(string label) => w.Label(label);

        public string NewLabel() => w.NewLabel();
    }

    // The row writer's text (its registers numbered in turn, so a range is its next ones).
    private sealed class RowText(RowWriter w) : IGcnText
    {
        public string V() => w.V();

        public string S() => w.S();

        public string SPair() => w.SPair();

        public int Range(int count)
        {
            int first = int.Parse(w.V().AsSpan(2), CultureInfo.InvariantCulture);
            for (int i = 1; i < count; i++)
            {
                _ = w.V();
            }

            return first;
        }

        public void L(FormattableString line) => w.L(line);

        public void Label(string label) => w.Label(label);

        public string NewLabel() => w.NewLabel();
    }

    /// <summary>
    /// The per-value registers of a described kernel: each a fresh virtual register (the assembler's allocator keeps one live
    /// interval a virtual register, so a register used once lives from its write to its read alone; a set taken in turn
    /// would live through every use of it).
    /// </summary>
    private sealed class Temps(IGcnText w)
    {
        /// <summary>A register for an arithmetic result.</summary>
        public string Alu() => w.V();

        /// <summary>A register for a load's destination.</summary>
        public string Load() => w.V();

        /// <summary>A register for a decoded value kept for a few products.</summary>
        public string Value() => w.V();

        /// <summary>The first of four adjacent registers for a four-word load's destination.</summary>
        public int Quad() => w.Range(4);
    }

    /// <summary>
    /// Decodes one pattern's values in registers (see the file's header): each word of the pattern loaded the first time a
    /// value needs it, each factor's number once a chunk, each value as the plan reads it.
    /// </summary>
    // A split lane's regions of its pattern (RowsProduct's, UnitReader's): each code field index's first byte (the pattern's
    // plus the whole words of the lane's t steps), the lane's bit within that word where a step is not whole words (null
    // where it is), and the most whole words any lane's region starts past the pattern's.
    private sealed record SplitRegions(string[] Offsets, string?[] Shifts, int[] MostWords);

    private sealed class UnitReader
    {
        private readonly IGcnText _w;
        private readonly Temps _t;
        private readonly HipTypePlan _plan;
        private readonly string _weights, _tables, _offset, _unitOffset;
        private readonly string? _below, _shift, _byteInWord;
        private readonly string?[] _words, _physical, _unitWords;

        // The pattern's whole 16-byte runs where it is a whole number of them (WordPatterns, not periodic): a word of one
        // is loaded with its run's other three, one global_load_dwordx4 a run (the 4-byte alignment a multi-word load needs
        // holds: the pattern starts on a whole word); 0 where its words are loaded one at a time.
        private readonly int _quads;

        // A periodic plan's fields read 16 bytes at a time (`quads`, DescribedQuadsOffered): `_runs` runs of four words from
        // word `_runFirst` of the pattern (its fields' words and no other, so nothing past the row is read); none: -1, 0.
        private readonly int _runFirst = -1, _runs;

        // A split lane's code fields (HipTypePlan.SplitSteps): field index j's words read from its region (SplitRegions),
        // each word loaded once a region, and where the region starts within a word each word joined with the next at the
        // lane's bit, once; null for a lane that reads its pattern itself.
        private readonly SplitRegions? _regions;
        private readonly string?[][]? _laneWords, _joinedWords;
        private string? _lastWord;
        private readonly string?[][] _numbers;
        private readonly int[][] _numberChunk;
        private string? _minProduct;
        private int _minChunkKey = -1;

        // Where the pattern's words were loaded before the reader decodes them (a late decode's: word i in the register it
        // gives), or null where the reader loads each word itself.
        private readonly Func<int, string>? _wordSource;

        /// <summary>
        /// A reader of the pattern whose first byte is <paramref name="offset"/> (a register) bytes past
        /// <paramref name="weights"/>, of the unit whose first byte is <paramref name="unitOffset"/> (a periodic plan's
        /// factors count from it). <paramref name="regions"/>, for a lane of a split pattern: each code field index's
        /// region (HipTypePlan.SplitSteps), the value asked being lane 0's place. <paramref name="quads"/>: a periodic plan's
        /// fields read 16 bytes at a time (DescribedQuadsOffered); <paramref name="read"/>: the numbers of its Fixed factors
        /// already read (FixedNumbers' of a reader of the unit), at each factor's index (the scales', then the minimums').
        /// <paramref name="loaded"/>: word i of the pattern already loaded, in the register it gives (a pattern on whole words
        /// alone, not periodic, no regions): the reader loads none of the pattern's words, its decode the same.
        /// </summary>
        public UnitReader(IGcnText w, Temps t, HipTypePlan plan, string weights, string tables, string offset, string unitOffset, SplitRegions? regions = null,
            bool quads = false, string?[]? read = null, Func<int, string>? loaded = null)
        {
            (_w, _t, _plan, _weights, _tables, _offset, _unitOffset) = (w, t, plan, weights, tables, offset, unitOffset);
            _regions = regions;
            if (loaded is not null && (!plan.WordPatterns || plan.Periodic || regions is not null || quads))
            {
                throw new ArgumentException("Words loaded before the reader are taken for a pattern on whole words alone (not periodic, no regions, no runs of fields).");
            }

            _wordSource = loaded;
            if (quads)
            {
                (_runFirst, _runs) = FieldRuns(plan);
            }

            // The bytes the pattern's fields and factors reach (a periodic plan's fields may start past its stride's first).
            int extent = plan.PatternBytes;
            foreach (var f in plan.Fields.SelectMany(v => v).Concat(plan.Scales.Concat(plan.Mins).Where(f => !f.Fixed).SelectMany(f => f.Chunks.SelectMany(c => c))))
            {
                extent = Math.Max(extent, f.Byte + (f.Radix != 0 ? 1 : (f.Shift + f.Bits + 7) / 8));
            }

            int words = (extent + 3) / 4;
            _words = new string?[words + 1];
            if (regions is not null)
            {
                _laneWords = new string?[regions.Offsets.Length][];
                _joinedWords = new string?[regions.Offsets.Length][];
                for (int j = 0; j < regions.Offsets.Length; j++)
                {
                    _laneWords[j] = new string?[words + 3];
                    _joinedWords[j] = new string?[words + 2];
                }
            }

            _quads = plan.WordPatterns && !plan.Periodic && plan.PatternBytes % 16 == 0 ? plan.PatternBytes / 16 : 0;
            _physical = new string?[words + 2];
            _unitWords = new string?[plan.Periodic ? 64 : 0];
            var factors = plan.Scales.Concat(plan.Mins).ToArray();
            _numbers = new string?[factors.Length][];
            _numberChunk = new int[factors.Length][];
            for (int f = 0; f < factors.Length; f++)
            {
                _numbers[f] = new string?[1];
                _numberChunk[f] = [-1];
                if (factors[f].Fixed && factors[f].Number.Width == 1 && read?[f] is { } number)
                {
                    (_numbers[f][0], _numberChunk[f][0]) = (number, 0);    // the row's, read once before the rounds
                }
            }

            if (!plan.WordPatterns)
            {
                _below = w.V();
                _byteInWord = w.V();
                _shift = w.V();
                w.L($"v_and_b32_e32 {_byteInWord}, 3, {offset}");
                w.L($"v_sub_u32_e32 {_below}, {offset}, {_byteInWord}         ; the word below the pattern's first byte");
                w.L($"v_lshlrev_b32_e32 {_shift}, 3, {_byteInWord}");
            }
        }

        // Word i of the pattern (its bytes 4i to 4i + 3; bytes past the pattern read as whatever the next word holds, or 0).
        // `region` 0 or more: word i of a split lane's region of that code field index (a word at a time: a lane's words of a
        // region lie apart, its pattern's other lanes reading the words between them), from the lane's bit where the region
        // starts within a word: its words i and i + 1 joined there.
        private string Word(int i, bool unit = false, int region = -1)
        {
            if (region >= 0 && _regions is { } regions)
            {
                if (regions.Shifts[region] is not { } shift)
                {
                    return RegionWord(regions, region, i);
                }

                if (_joinedWords![region][i] is { } joined)
                {
                    return joined;
                }

                string joinedWord = _w.V();
                _w.L($"v_alignbit_b32 {joinedWord}, {RegionWord(regions, region, i + 1)}, {RegionWord(regions, region, i)}, {shift}");
                return _joinedWords[region][i] = joinedWord;
            }

            if (unit)
            {
                // A periodic plan's factor: word i of the unit (its units are whole words: WordPatterns).
                return _unitWords[i] ??= LoadWord(_unitOffset, i);
            }

            if (_words[i] is { } known)
            {
                return known;
            }

            if (_wordSource is { } source)
            {
                return _words[i] = source(i);                              // (loaded before the reader: a late decode's)
            }

            if (i >= _runFirst && i < _runFirst + 4 * _runs)
            {
                // A periodic plan's run of four of its fields' words, loaded at once (each kept for the values that read it).
                int first = _t.Quad(), at = _runFirst + (i - _runFirst) / 4 * 4;
                _w.L($"global_load_dwordx4 %v[{first}:{first + 3}], {Near(_w, _offset, 4 * at, out int imm)}, {_weights}{ProductWriter.Offset(imm)}");
                for (int j = 0; j < 4; j++)
                {
                    _words[at + j] = string.Create(CultureInfo.InvariantCulture, $"%v{first + j}");
                }

                return _words[i]!;
            }

            string word;
            if (_plan.WordPatterns && i / 4 < _quads)
            {
                // The word's 16-byte run, its four words loaded at once (each kept for the values that read it).
                int first = _t.Quad(), run = i / 4;
                _w.L($"global_load_dwordx4 %v[{first}:{first + 3}], {Near(_w, _offset, 16 * run, out int imm)}, {_weights}{ProductWriter.Offset(imm)}");
                for (int j = 0; j < 4; j++)
                {
                    _words[4 * run + j] = string.Create(CultureInfo.InvariantCulture, $"%v{first + j}");
                }

                return _words[i]!;
            }
            else if (_plan.WordPatterns)
            {
                word = LoadWord(_offset, i);
            }
            else
            {
                word = _w.V();
                _w.L($"v_alignbit_b32 {word}, {Physical(i + 1)}, {Physical(i)}, {_shift}");
            }

            return _words[i] = word;
        }

        // Word i past `offset` (a whole word), loaded in a fresh register.
        // Word i of a split lane's region `region`, loaded once: where some lane's word i may lie past the pattern (a word
        // joined with the one past a field's: its bits never the field's), read at the pattern's last word at most, so
        // nothing past the storage is read.
        private string RegionWord(SplitRegions regions, int region, int i)
        {
            if (_laneWords![region][i] is { } known)
            {
                return known;
            }

            if (4 * (i + regions.MostWords[region]) + 4 <= _plan.PatternBytes)
            {
                return _laneWords[region][i] = LoadWord(regions.Offsets[region], i);
            }

            if (_lastWord is null)
            {
                _lastWord = _w.V();
                _w.L($"v_add_u32_e32 {_lastWord}, {Literal(_plan.PatternBytes - 4)}, {_offset}      ; the pattern's last word");
            }

            string at = _w.V(), word = _w.V();
            _w.L($"v_add_u32_e32 {at}, {Literal(4 * i)}, {regions.Offsets[region]}");
            _w.L($"v_min_u32_e32 {at}, {_lastWord}, {at}");
            _w.L($"global_load_dword {word}, {at}, {_weights}");
            return _laneWords[region][i] = word;
        }

        private string LoadWord(string offset, int i)
        {
            string word = _w.V();
            _w.L($"global_load_dword {word}, {Near(_w, offset, 4 * i, out int imm)}, {_weights}{ProductWriter.Offset(imm)}");
            return word;
        }

        // Physical word j from the word below the pattern's first byte (a pattern not on a whole word): read where it holds a
        // byte of the pattern, else 0 (a word past the pattern's last byte may lie past the storage).
        private string Physical(int j)
        {
            if (_physical[j] is { } known)
            {
                return known;
            }

            string word = _w.V();
            int bytes = _plan.PatternBytes;
            // Word j holds a byte of the pattern when byteInWord + bytes − 1 ≥ 4j: always where 4j ≤ bytes − 1, never where
            // 4j > bytes + 2, else where byteInWord ≥ 4j − bytes + 1.
            if (4 * j <= bytes - 1)
            {
                _w.L($"global_load_dword {word}, {Near(_w, _below!, 4 * j, out int imm)}, {_weights}{ProductWriter.Offset(imm)}");
            }
            else if (4 * j > bytes + 2)
            {
                _w.L($"v_mov_b32_e32 {word}, 0");
            }
            else
            {
                string saved = _w.SPair(), near = Near(_w, _below!, 4 * j, out int imm);
                _w.L($"v_mov_b32_e32 {word}, 0");
                _w.L($"v_cmp_le_u32_e32 vcc, {4 * j - bytes + 1}, {_byteInWord}");
                _w.L($"s_and_saveexec_b64 {saved}, vcc");
                _w.L($"global_load_dword {word}, {near}, {_weights}{ProductWriter.Offset(imm)}");
                _w.L($"s_or_b64 exec, exec, {saved}");
            }

            return _physical[j] = word;
        }

        // A field's bits (a radix's digit) in a fresh register (`unit`: from the unit's first byte; `region`: a split lane's
        // code field index, Word's).
        private string Field(HipField f, bool unit = false, int region = -1)
        {
            if (f.Radix != 0)
            {
                string b = Bits(8 * f.Byte, 8, unit), d = _t.Alu();
                int power = 1;
                for (int i = 0; i < f.Digit; i++)
                {
                    power *= f.Radix;
                }

                _w.L($"v_mul_u32_u24_e32 {d}, {Literal(power)}, {b}");
                _w.L($"v_and_b32_e32 {d}, 0xff, {d}");
                _w.L($"v_mul_u32_u24_e32 {d}, {Literal(f.Radix)}, {d}");
                _w.L($"v_lshrrev_b32_e32 {d}, 8, {d}");
                return d;
            }

            return Bits(8 * f.Byte + f.Shift, f.Bits, unit, region);
        }

        // Bits [bit, bit + count) of the pattern (count at most 32; `unit`: of the unit; `region`: Word's).
        private string Bits(int bit, int count, bool unit = false, int region = -1)
        {
            int i = bit >> 5, s = bit & 31;
            if (s == 0 && count == 32)
            {
                return Word(i, unit, region);
            }

            string r = _t.Alu();
            if (s + count <= 32)
            {
                _w.L($"v_bfe_u32 {r}, {Word(i, unit, region)}, {s}, {count}");
                return r;
            }

            _w.L($"v_alignbit_b32 {r}, {Word(i + 1, unit, region)}, {Word(i, unit, region)}, {s}");
            if (count < 32)
            {
                _w.L($"v_bfe_u32 {r}, {r}, 0, {count}");
            }

            return r;
        }

        // A code or a factor's bits: its fields joined, the lowest first (`unit`: from the unit's first byte; `code`: a value's
        // code, whose fields a split lane reads from its regions).
        private string Joined(HipField[] fields, bool unit = false, bool code = false)
        {
            string joinedCode = Field(fields[0], unit, code ? 0 : -1);
            if (fields[0].Low != 0)
            {
                string moved = _t.Alu();
                _w.L($"v_lshlrev_b32_e32 {moved}, {fields[0].Low}, {joinedCode}");
                joinedCode = moved;
            }

            for (int p = 1; p < fields.Length; p++)
            {
                string joined = _t.Alu();
                _w.L($"v_lshl_or_b32 {joined}, {Field(fields[p], unit, code ? p : -1)}, {fields[p].Low}, {joinedCode}");
                joinedCode = joined;
            }

            return joinedCode;
        }

        // The number `n` reads from `bits` (an entry's number `within` of a table), its addition made; in a fresh register
        // where it is kept (a chunk's factor), else in one of the per-value sets.
        private string Number(HipNumber n, string bits, int within, bool kept = false)
        {
            string f = kept ? _w.V() : n.Read == HipRead.Table ? _t.Load() : _t.Alu();
            switch (n.Read)
            {
                case HipRead.Unsigned:
                    _w.L($"v_cvt_f32_u32_e32 {f}, {bits}");
                    break;
                case HipRead.Signed:
                    string extended = bits;
                    if (n.Bits < 32)
                    {
                        extended = _t.Alu();
                        _w.L($"v_bfe_i32 {extended}, {bits}, 0, {n.Bits}");
                    }

                    _w.L($"v_cvt_f32_i32_e32 {f}, {extended}");
                    break;
                case HipRead.Half:
                    _w.L($"v_cvt_f32_f16_e32 {f}, {bits}");
                    break;
                case HipRead.High:
                    _w.L($"v_lshlrev_b32_e32 {f}, {32 - n.Bits}, {bits}");
                    break;
                case HipRead.Float32:
                    _w.L($"v_mov_b32_e32 {f}, {bits}");
                    break;
                default:
                    string at = _t.Alu();
                    int entry = 4 * n.Width;
                    if (BitOperations.IsPow2(entry))
                    {
                        _w.L($"v_lshlrev_b32_e32 {at}, {BitOperations.Log2((uint)entry)}, {bits}");
                    }
                    else
                    {
                        _w.L($"v_mul_u32_u24_e32 {at}, {Literal(entry)}, {bits}");
                    }

                    int first = 4 * (n.TableAt + within);
                    if (first != 0)
                    {
                        _w.L($"v_add_u32_e32 {at}, {Literal(first)}, {at}");
                    }

                    _w.L($"global_load_dword {f}, {at}, {_tables}");
                    break;
            }

            if (n.Add != 0f)
            {
                _w.L($"v_add_f32_e32 {f}, {FloatLiteral(n.Add)}, {f}");
            }

            return f;
        }

        // Factor f's number value v takes (a number a chunk read once; a vector factor's a value at a time).
        private string FactorNumber(int f, HipFactor factor, int v)
        {
            int j = v / factor.Values;
            if (factor.Number.Width > 1)
            {
                return Number(factor.Number, Joined(factor.Chunks[j], factor.Fixed), v % factor.Values % factor.Number.Width);
            }

            if (_numberChunk[f][0] != j)
            {
                _numbers[f][0] = Number(factor.Number, Joined(factor.Chunks[j], factor.Fixed), 0, kept: true);
                _numberChunk[f][0] = j;
            }

            return _numbers[f][0]!;
        }

        /// <summary>
        /// The numbers of the plan's Fixed factors of one value a factor (the scales', then the minimums', at their indexes;
        /// null for the others), read from the unit as the values read them, each in a register of its own: read once a row
        /// and handed to each pattern's reader (its constructor's <c>read</c>).
        /// </summary>
        public string?[] FixedNumbers()
        {
            var factors = _plan.Scales.Concat(_plan.Mins).ToArray();
            var numbers = new string?[factors.Length];
            for (int f = 0; f < factors.Length; f++)
            {
                if (factors[f].Fixed && factors[f].Number.Width == 1)
                {
                    numbers[f] = FactorNumber(f, factors[f], 0);
                }
            }

            return numbers;
        }

        /// <summary>
        /// Issues the loads of every word value <paramref name="v"/> reads (its code's fields and its chunk's factors'),
        /// so a set of values preloaded together waits for its loads once; a pattern not on whole words, the physical words
        /// each of its words joins (the joins left to the reads, as before); a split lane's loads as before.
        /// </summary>
        public void Preload(int v)
        {
            if (_regions is not null)
            {
                return;
            }

            foreach (var f in _plan.Fields[v])
            {
                Touch(f);
            }

            foreach (var factor in _plan.Scales.Concat(_plan.Mins))
            {
                if (factor.Fixed)
                {
                    continue;
                }

                foreach (var f in factor.Chunks[v / factor.Values])
                {
                    Touch(f);
                }
            }
        }

        /// <summary>
        /// Preload's for any reader: a split lane's (regions) code fields' words issued from their regions (a region that
        /// starts within a word: both words it joins, the join left to the read), its factors' words as Preload issues them;
        /// a reader of its own pattern, Preload's.
        /// </summary>
        public void PreloadValue(int v)
        {
            if (_regions is not { } regions)
            {
                Preload(v);
                return;
            }

            var fields = _plan.Fields[v];
            for (int p = 0; p < fields.Length; p++)
            {
                var f = fields[p];
                if (f.Radix != 0)
                {
                    Touch(f);                                             // a radix's digit reads the pattern's own word (Field's)
                    continue;
                }

                int first = 8 * f.Byte + f.Shift;
                for (int i = first >> 5; i <= (first + f.Bits - 1) >> 5; i++)
                {
                    _ = RegionWord(regions, p, i);
                    if (regions.Shifts[p] is not null)
                    {
                        _ = RegionWord(regions, p, i + 1);
                    }
                }
            }

            foreach (var factor in _plan.Scales.Concat(_plan.Mins))
            {
                if (factor.Fixed)
                {
                    continue;
                }

                foreach (var f in factor.Chunks[v / factor.Values])
                {
                    Touch(f);
                }
            }
        }

        // The words a field's bits lie in, loaded (Word: once each); a pattern not on whole words, the two physical words
        // each of them joins (Physical: once each), the join made where the word is read.
        private void Touch(HipField f)
        {
            int first = f.Radix != 0 ? 8 * f.Byte : 8 * f.Byte + f.Shift, bits = f.Radix != 0 ? 8 : f.Bits;
            for (int i = first >> 5; i <= (first + bits - 1) >> 5; i++)
            {
                if (_plan.WordPatterns)
                {
                    _ = Word(i);
                }
                else
                {
                    _ = Physical(i);
                    _ = Physical(i + 1);
                }
            }
        }

        /// <summary>
        /// Value <paramref name="v"/>'s code as an int32, in a fresh register: its number plus the code offset (the digits
        /// lane's int8, HipTypePlan.DigitsAdd), a signed code sign-extended.
        /// </summary>
        public string Integer(int v)
        {
            var code = _plan.Code;
            string integer = Joined(_plan.Fields[v], code: true);
            if (code.Read == HipRead.Signed && code.Bits < 32)
            {
                string extended = _t.Alu();
                _w.L($"v_bfe_i32 {extended}, {integer}, 0, {code.Bits}");
                integer = extended;
            }

            if (_plan.DigitsAdd != 0)
            {
                string added = _t.Alu();
                _w.L($"v_add_u32_e32 {added}, {IntegerLiteral(_plan.DigitsAdd)}, {integer}");
                integer = added;
            }

            return integer;
        }

        /// <summary>The scales' product of value <paramref name="v"/>'s chunk (each scale's number read once a chunk), in a kept register; null where the plan has none.</summary>
        public string? ScaleProduct(int v) => Product(0, _plan.Scales, v);

        /// <summary>The minimums' product of value <paramref name="v"/>'s chunk, in a kept register; null where the plan has none.</summary>
        public string? MinProduct(int v) => Product(_plan.Scales.Length, _plan.Mins, v);

        // The product of `factors`' numbers (the reader's factors `first` on) of value v's chunk, or null where there are none.
        private string? Product(int first, HipFactor[] factors, int v)
        {
            if (factors.Length == 0)
            {
                return null;
            }

            string product = FactorNumber(first, factors[0], v);
            for (int f = 1; f < factors.Length; f++)
            {
                string next = _w.V();
                _w.L($"v_mul_f32_e32 {next}, {product}, {FactorNumber(first + f, factors[f], v)}");
                product = next;
            }

            return product;
        }

        /// <summary>Value <paramref name="v"/> of the pattern, in a fresh register.</summary>
        public string Value(int v)
        {
            var code = _plan.Code;
            string value = Number(code, Joined(_plan.Fields[v], code: true), code.Width > 1 ? v % code.Width : 0);
            for (int f = 0; f < _plan.Scales.Length; f++)
            {
                string scaled = _t.Alu();
                _w.L($"v_mul_f32_e32 {scaled}, {value}, {FactorNumber(f, _plan.Scales[f], v)}");
                value = scaled;
            }

            if (_plan.Mins.Length == 0)
            {
                return value;
            }

            // The minimums' product, once for each set of their chunks (a vector minimum: a value at a time).
            int key = 0;
            bool vector = false;
            for (int f = 0; f < _plan.Mins.Length; f++)
            {
                key = key * 1024 + v / _plan.Mins[f].Values;
                vector |= _plan.Mins[f].Number.Width > 1;
            }

            if (vector || key != _minChunkKey || _minProduct is null)
            {
                string product = FactorNumber(_plan.Scales.Length, _plan.Mins[0], v);
                for (int f = 1; f < _plan.Mins.Length; f++)
                {
                    string next = vector ? _t.Alu() : _w.V();
                    _w.L($"v_mul_f32_e32 {next}, {product}, {FactorNumber(_plan.Scales.Length + f, _plan.Mins[f], v)}");
                    product = next;
                }

                (_minProduct, _minChunkKey) = (product, vector ? -1 : key);
            }

            string result = _t.Alu();
            if (_plan.MinsAdded)
            {
                _w.L($"v_add_f32_e32 {result}, {value}, {_minProduct}");
            }
            else
            {
                _w.L($"v_sub_f32_e32 {result}, {value}, {_minProduct}");
            }

            return result;
        }
    }
}
