// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Gpu.Cuda;

namespace Idrak.Gpu.Hip;

// HIP's attention on its own GCN kernels (GcnKernels.Attention.cs), where CUDA overrides it: decoding and the tiled form
// over a float32 key/value cache (the log-sum-exp for training, windows and soft-caps), attention over
// key ranges (grouped heads, tables of ranges, the log-sum-exp) and its strided form read in place from a layer's packed
// rows. One block of 256 takes a query row (min(rows, the device's
// grid) blocks; the kernels walk the rows grid-stride, rule 84) and, for few rows over many keys, a split of its keys
// in grid y (rule 81): at most 64 splits and 4,096 blocks, chunks of whole tiles. Decoding's split count (the decoding
// kernels, and the span kernels of a cache of stored rows causal from the position) is measured per shape on the device
// as CUDA's and Vulkan's are (TuneOp.DecodeSplits: the kernel, the rows' class, the capacity's class, the head size; timed
// over a full cache, a tie re-timed in the real pass; a class not measured yet, while nothing can be measured (a profile,
// a recording), the nearest measured capacity class's within ComputeResources.TuningNeighbourOctaves, lent until its
// own is measured; a float16 cache's head of a multiple of 8 up to 256 measures each count with
// attention_decode_h and with attention_decode_h_deep, its deep loads, under a key of its own, IDRAK_HIP_HIDE's
// attention.deep leaving the deep form out), and so is the split count of attention over tables of ranges (the span
// kernels over their real tables, keyed by the key rows' class), where IDRAK_HIP_ATTENTION_SPLIT does not give the
// positions a split. A prompt's lane is measured too (TuneOp.AttentionPath 200: the tiled kernel at 2, 4 or 8 rows a
// block against the decoding kernel at a block a row, the tie rule's), where IDRAK_HIP_ATTENTION_ROWS does not give the
// rows; over a float16 cache too (TiledHalf: attention_tiled_r{R}_h against attention_decode_h, the key's float16 flag
// apart; IDRAK_HIP_HIDE's attention.tiled.h leaves the tiled lanes out) and over stored rows causal from the position
// (TiledStored: attention_tiled_r{R}_sb and _s8 against their span kernel; attention.tiled.stored). A row's sums take
// one order for a split count, and each row's last split block (IDRAK_HIP_FINISH=block, the default: one launch) or
// attention_merge_f32 adds the splits' parts in split order. Each launch is labelled for --profile with its shape
// (rows x positions x head size, the positions the cache's capacity or the key rows: an upper bound, the filled length
// being on the device) and its floating-point operations (Cost). The host fallback takes over when the kernels are
// unavailable, a head is past GcnKernels.AttentionMaxDim, a block may not have the kernels' LDS, or a key/value head
// spans 4 GiB or more (the kernels' 32-bit offsets within a head).
internal sealed unsafe partial class HipBackend
{
    /// <summary>
    /// The setting for the key positions one split of a row's keys takes (a multiple of 256; 0 turns splits off). Unset,
    /// decoding's split count is measured per shape and the other splits take 512 positions.
    /// </summary>
    internal const string AttentionSplitVariable = "IDRAK_HIP_ATTENTION_SPLIT";

    // The part floats a split launch may take (rows × splits × (dim + 2)), and the blocks (rows × splits) it adds splits up to.
    private const long AttentionMostPartFloats = 1L << 24;
    private const int AttentionSplitBlocks = 4096;

    /// <summary>
    /// Key positions a split of a row's keys takes (IDRAK_HIP_ATTENTION_SPLIT, <paramref name="setting"/>): 512 by default,
    /// a whole number rounded up to a multiple of the 256-key tile, 0 for no splits.
    /// </summary>
    internal static int AttentionSplitPositions(string? setting)
    {
        if (!int.TryParse(setting, NumberStyles.None, CultureInfo.InvariantCulture, out int positions))
        {
            return 2 * GcnKernels.AttentionTile;
        }

        return positions == 0 ? 0 : (int)Math.Min(1 << 30, ((long)positions + GcnKernels.AttentionTile - 1) / GcnKernels.AttentionTile * GcnKernels.AttentionTile);
    }

    /// <summary>The positions a split <c>IDRAK_HIP_ATTENTION_SPLIT</c> (<paramref name="setting"/>) gives (<see cref="AttentionSplitPositions"/>), or null where it gives none: decoding then measures its splits.</summary>
    internal static int? AttentionSplitSetting(string? setting) =>
        int.TryParse(setting, NumberStyles.None, CultureInfo.InvariantCulture, out _) ? AttentionSplitPositions(setting) : null;

    private static readonly int? SplitSetting = AttentionSplitSetting(Environment.GetEnvironmentVariable(AttentionSplitVariable));

    private static readonly int SplitPositions = SplitSetting ?? AttentionSplitPositions(null);

    /// <summary>
    /// Tests and benchmarks only: the measured splits' count (decoding's and over tables: a row's keys over that many
    /// blocks, within the shape's limits, <see cref="AttentionSplitsOf"/>) instead of the measured one or
    /// IDRAK_HIP_ATTENTION_SPLIT's.
    /// </summary>
    internal static int? DecodeSplits { get; set; }

    // The split counts a known choice may hold (it is applied through the shape's limits, AttentionSplitsOf): 1 to 64, and
    // past DeepSplit the same counts with the deep form (a choice of DeepSplit + n: n splits, attention_decode_h_deep).
    private static readonly int[] SplitCounts = [.. Enumerable.Range(1, 2 * GcnKernels.AttentionMostSplits)];

    // A known choice past it takes the deep form (its count the choice less this); a key's variant + DeepVariant where the
    // deep form is measured beside the plain one (a key of its own: a choice made without it is not read as made with it).
    private const int DeepSplit = GcnKernels.AttentionMostSplits;

    /// <summary>A decoding split key's variant past the kernel's where its deep form is measured beside it (<see cref="DeepOffered"/>).</summary>
    internal const int DeepVariant = 128;

    /// <summary>
    /// Whether a float16 cache's decoding of head size <paramref name="dim"/> measures attention_decode_h_deep beside
    /// attention_decode_h (its key's variant + <see cref="DeepVariant"/>): a head of a multiple of 8 up to
    /// GcnKernels.AttentionDeepMaxDim, IDRAK_HIP_HIDE's attention.deep not set (where the device loads the kernel).
    /// </summary>
    internal static bool DeepOffered(int dim) => dim % 8 == 0 && dim <= GcnKernels.AttentionDeepMaxDim && !AttentionDeepHidden;

    /// <summary>
    /// Whether IDRAK_HIP_HIDE's "attention.deep" leaves the float16 cache's decoding kernel with deep loads
    /// (attention_decode_h_deep) out of its split's measurement, every count then attention_decode_h's alone (tests set it).
    /// </summary>
    internal static bool AttentionDeepHidden { get; set; } = HideNames(Environment.GetEnvironmentVariable(HideVariable), "attention.deep");

    // The counts decoding's splits are measured among (each taken where the shape's tiles give it splits of its own).
    private static readonly int[] SplitLadder = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64];

    /// <summary>
    /// The setting for the query rows a tiled attention block takes (attention_tiled_r{R}_f32, over a float16 cache
    /// attention_tiled_r{R}_h: 2, 4 or 8 rows of a head sharing each key and value tile; 0 or 1: a block a row, the
    /// decoding kernel), within what the device's LDS per block allows (rule 84), where one split takes the keys. Unset:
    /// measured per shape (PromptLane).
    /// </summary>
    internal const string AttentionRowsVariable = "IDRAK_HIP_ATTENTION_ROWS";

    /// <summary>The rows a block <c>IDRAK_HIP_ATTENTION_ROWS</c> (<paramref name="setting"/>) asks for: a whole number from 0, or null to measure them.</summary>
    internal static int? AttentionRowsSetting(string? setting) =>
        int.TryParse(setting, NumberStyles.None, CultureInfo.InvariantCulture, out int rows) ? rows : null;

    /// <summary>The rows a tiled attention block takes as IDRAK_HIP_ATTENTION_ROWS gives them (null: measured); tests and benchmarks set it too.</summary>
    internal static int? ForcedAttentionRows { get; set; } = AttentionRowsSetting(Environment.GetEnvironmentVariable(AttentionRowsVariable));

    /// <summary>
    /// The rows a tiled attention block takes for <paramref name="rowsPerHead"/> rows of a head: the most of
    /// <see cref="GcnKernels.AttentionTiledRows"/> within <paramref name="wanted"/> (unset: 8), the rows of a head and an
    /// LDS of <paramref name="ldsPerBlock"/> bytes; 1 when none fits (a block a row).
    /// </summary>
    internal static int AttentionTiledRowsFor(int rowsPerHead, int ldsPerBlock, int? wanted)
    {
        int most = Math.Min(wanted ?? int.MaxValue, rowsPerHead), chosen = 1;
        foreach (int rows in GcnKernels.AttentionTiledRows)
        {
            if (rows <= most && GcnKernels.AttentionTiledLdsBytes(rows) <= ldsPerBlock)
            {
                chosen = rows;
            }
        }

        return chosen;
    }

    /// <summary>
    /// The splits of <paramref name="rows"/> rows' keys over <paramref name="positions"/> positions of head size
    /// <paramref name="dim"/>, <paramref name="perSplit"/> positions a split: (1, positions) without splits, else the split
    /// count and the positions a split takes (a multiple of the tile). From the shapes alone (rule 86): at most
    /// <see cref="GcnKernels.AttentionMostSplits"/> splits, rows × splits up to 4,096 blocks, parts within 2^24 floats.
    /// </summary>
    internal static (int Splits, int Chunk) AttentionSplits(int rows, int positions, int dim, int perSplit) =>
        perSplit <= 0 || positions <= perSplit || rows <= 0
            ? (1, Math.Max(positions, 1))
            : AttentionSplitsOf(rows, positions, dim, (int)Math.Min(int.MaxValue, ((long)positions + perSplit - 1) / perSplit));

    /// <summary>
    /// The splits of <paramref name="rows"/> rows' keys over <paramref name="positions"/> positions of head size
    /// <paramref name="dim"/> for <paramref name="wanted"/> splits: at most <see cref="GcnKernels.AttentionMostSplits"/>,
    /// rows × splits up to 4,096 blocks, parts within 2^24 floats, each split's positions a multiple of the tile (so
    /// fewer splits where the tiles give fewer); (1, positions) for one.
    /// </summary>
    internal static (int Splits, int Chunk) AttentionSplitsOf(int rows, int positions, int dim, int wanted)
    {
        int whole = Math.Max(positions, 1);
        if (wanted <= 1 || rows <= 0 || positions <= 0)
        {
            return (1, whole);
        }

        long splits = Math.Min(Math.Min(wanted, GcnKernels.AttentionMostSplits), Math.Max(1, AttentionSplitBlocks / rows));
        while (splits > 1 && rows * splits * (dim + 2L) > AttentionMostPartFloats)
        {
            splits--;
        }

        if (splits <= 1)
        {
            return (1, whole);
        }

        long chunk = ((positions + splits - 1) / splits + GcnKernels.AttentionTile - 1) / GcnKernels.AttentionTile * GcnKernels.AttentionTile;
        splits = (positions + chunk - 1) / chunk;
        return splits <= 1 ? (1, whole) : ((int)splits, (int)chunk);
    }

    /// <summary>The cost of an attention or shape kernel from the tables at the top of GcnKernels.Attention.cs and .Shapes.cs, else a training kernel's (TrainingCost); (0, 0) for another.</summary>
    private static (double Flops, double Bytes) AttentionShapeCost(string kernel, bool variant) => kernel switch
    {
        "attention_decode_f32" or "attention_spans_f32" => (4, 8),                // per row × position × dimension
        "attention_decode_h" or "attention_decode_h_deep" or "attention_spans_h" or "attention_spans_sb" => (4, 4),   // 16-bit rows: two bytes a key's value and a value's
        "attention_spans_s8" or "attention_spans_s8g" => (4, 2),                  // int8 rows: a byte each (the rows' scales left out)
        "kv_write_h" or "kv_write_sb" => (0, 24),                                 // per word of keys and of values
        "kv_write_s8" or "kv_write_s8g" => (3, 5),                                                  // per value of a row: its division, rounding and hold; 4 bytes in, 1 out
        "norm_rope_heads_h" or "norm_rope_heads_sb" => (7, 18),                   // per element: norm_rope_heads_f32's, keys and values stored in two bytes
        "norm_rope_heads_s8" or "norm_rope_heads_s8g" => (9, 17),                                          // per element: with an int8 row's division and rounding, a byte stored
        "attention_merge_f32" => (3, 4),                                          // per row × split × dimension
        "attention_tiled_r2_f32" => (4, 4),                                       // per row × position × dimension: K and V once for R rows
        "attention_tiled_r4_f32" => (4, 2),
        "attention_tiled_r8_f32" => (4, 1),
        "attention_tiled_r2_h" => (4, 2),                                         // a float16 cache: two bytes a key's value and a value's, once for R rows
        "attention_tiled_r4_h" => (4, 1),
        "attention_tiled_r8_h" => (4, 0.5),
        "attention_tiled_r2_hs" => (4, 2),                                        // the float16 cache's split-rows form: the _h form's bytes
        "attention_tiled_r4_hs" => (4, 1),
        "attention_tiled_r8_hs" => (4, 0.5),
        "attention_tiled_r2_sb" => (4, 2),                                        // bfloat16 rows: two bytes a key's value and a value's
        "attention_tiled_r4_sb" => (4, 1),
        "attention_tiled_r8_sb" => (4, 0.5),
        "attention_tiled_r2_s8" or "attention_tiled_r2_s8g" => (4, 1),            // int8 rows: a byte each (the rows' scales left out)
        "attention_tiled_r4_s8" or "attention_tiled_r4_s8g" => (4, 0.5),
        "attention_tiled_r8_s8" or "attention_tiled_r8_s8g" => (4, 0.25),
        "kv_write_f32" or "gather_f32" or "index_words_f32" => (0, 8),
        "convert_f32_f16" or "convert_f32_bf16" or "convert_f16_f32" or "convert_bf16_f32" => (0, 6),   // per value: 4 bytes one way, 2 the other
        "convert_f32_i32" or "convert_i32_f32" => (1, 8),
        "decoder_mask_f32" => (0, 4),
        "permute_f32" or "copy2d_f32" => variant ? (1, 12) : (0, 8),             // variant: adding into the output
        _ => TrainingCost(kernel),                                          // GcnKernels.Training.cs's table
    };

    // An attention kernel for head size dim, or null: the kernels unavailable, a head past the kernels' slots, or a block
    // that may not have their LDS (the device's reported limit, rule 84).
    private GcnFunction? AttentionKernel(GcnKernelRef kernel, int dim) =>
        dim >= 1 && dim <= GcnKernels.AttentionMaxDim && GcnKernels.AttentionLdsBytes <= DeviceLimits.SharedMemoryPerBlock ? Gcn(kernel) : null;

    // The splits a launch of `rows` rows over `positions` keys takes here, or null when the device's grid has no room for them.
    private (int Splits, int Chunk)? SplitsFor(int rows, int positions, int dim)
    {
        var split = AttentionSplits(rows, positions, dim, SplitPositions);
        return split.Splits <= DeviceLimits.MaxGridDimY ? split : null;
    }

    // A launch whose split is chosen (DecodeSplit): its kernels, rows over positions of head size dim, the steps its rows
    // take, where its arguments hold the part pointer (and the counters after it), the position (-1: none, the ranges
    // from tables) and the chunk (the split count after it), its output's layout (LaunchAttention's), and the kernel's
    // deep form measured beside it where one is offered (attention_decode_h_deep; null: none).
    private readonly record struct SplitLaunch(GcnFunction Function, GcnFunction Merge, int Rows, int Positions, int Dim, int Steps, int PartArgument,
        int PositionArgument, int ChunkArgument, ulong Y, ulong LogSumExp, (int Heads, int Rows, int YBatch, int YHead, int YRow) Layout, GcnFunction? Deep = null);

    // The kernel's part of a split's key (TuneOp.DecodeSplits' variant): each kernel its own, + 8 for a window shorter
    // than the capacity (a row then reads the window), + 16 with a log-sum-exp written, + 32 over tables of ranges, + 64
    // with a bias (attention_spans_s8g: _s8's with 128).
    internal static int DecodeSplitVariant(string kernel, AttentionVariant variant, int capacity, bool logSumExp, bool tables = false, bool bias = false) => kernel switch
    {
        "attention_decode_f32" => 0,
        "attention_rows_f32" => 1,
        "attention_decode_h" => 2,
        "attention_spans_sb" => 3,
        "attention_spans_s8" => 4,
        "attention_spans_s8g" => 4 + 128,
        "attention_spans_h" => 5,
        "attention_spans_f32" => 6,
        _ => 7,
    } + (variant.Window > 0 && variant.Window < capacity ? 8 : 0) + (logSumExp ? 16 : 0) + (tables ? 32 : 0) + (bias ? 64 : 0);

    /// <summary>
    /// A split's key (TuneOp.DecodeSplits): the kernel's variant (<see cref="DecodeSplitVariant"/>), the rows' class, the
    /// positions' class (decoding's capacity as a cache grows, over tables a prompt's key rows: as CUDA's and Vulkan's key
    /// them) and the head size. A record a file keeps under an exact capacity reads as its class's (HipTuningTable.TryKnown).
    /// </summary>
    internal static TuneKey SplitKey(int variant, int rows, int positions, int dim) =>
        new(TuneOp.DecodeSplits, variant, TuneSizes.Class(rows), TuneSizes.Class(positions), dim);

    /// <summary>
    /// The split count decoding takes for <paramref name="key"/> without measuring it, into <paramref name="known"/>: its
    /// capacity class's own (measured, kept, or read from a file's record of an exact capacity in the class); where nothing
    /// can be measured now (<paramref name="canMeasure"/> false: a profile, a graph's recording), a lent one, the nearest
    /// measured capacity class's within ComputeResources.TuningNeighbourOctaves (HipTuningTable.TryLend). False where the
    /// key is to be measured (a lent count dropped first, so the measurement replaces it) or, with nothing to lend while it
    /// cannot be, where the formula's count stands.
    /// </summary>
    internal static bool DecodeSplitKnown(HipTuningTable table, TuneKey key, bool canMeasure, Func<int, int>? turn, out int known)
    {
        if (table.TryKnown(key, SplitCounts, out known, out bool lent, turn))
        {
            if (!lent || !canMeasure)
            {
                return true;
            }

            table.DropLent(key);                                               // measured now: its own replaces the neighbour's
            return false;
        }

        return !canMeasure && table.TryLend(key, SplitCounts, out known);
    }

    // The split for `launch`, decoding's or over tables (`formula`: IDRAK_HIP_ATTENTION_SPLIT's, or 512 positions a
    // split): the forced count (DecodeSplits), the setting's where it is given, else the count measured for the shape
    // (SplitKey), read without allocating once known; the formula's while nothing can be measured. `values` are the
    // launch's arguments (the formula's split in them), read for a measurement.
    private (int Splits, int Chunk) DecodeSplit(int variant, in SplitLaunch launch, ReadOnlySpan<ulong> values, (int Splits, int Chunk) formula) =>
        DecodeSplit(variant, launch, values, formula, out _);

    // The same, and whether the launch takes its deep form (launch.Deep): measured beside the plain form at every count
    // where one is offered, under the key's variant + DeepVariant; never where the count is forced, set or not measured.
    private (int Splits, int Chunk) DecodeSplit(int variant, in SplitLaunch launch, ReadOnlySpan<ulong> values, (int Splits, int Chunk) formula, out bool deep)
    {
        deep = false;
        if (DecodeSplits is int forced)
        {
            var split = AttentionSplitsOf(launch.Rows, launch.Positions, launch.Dim, forced);
            return split.Splits <= DeviceLimits.MaxGridDimY ? split : formula;
        }

        if (SplitSetting is not null || !Autotune)
        {
            return formula;
        }

        var key = SplitKey(variant + (launch.Deep is null ? 0 : DeepVariant), launch.Rows, launch.Positions, launch.Dim);
        if (DecodeSplitKnown(Tuning, key, CanMeasure, Turn, out int known))
        {
            deep = known > DeepSplit && launch.Deep is not null;
            var split = AttentionSplitsOf(launch.Rows, launch.Positions, launch.Dim, known > DeepSplit ? known - DeepSplit : known);
            return split.Splits <= DeviceLimits.MaxGridDimY ? split : formula;
        }

        Span<int> counts = stackalloc int[2 * (SplitLadder.Length + 1)];
        int count = DecodeSplitCandidates(launch.Rows, launch.Positions, launch.Dim, formula.Splits, DeviceLimits.MaxGridDimY, counts);
        int all = launch.Deep is null ? count : DeepSplitCandidates(counts, count);
        if (all <= 1 || !CanMeasure)
        {
            return formula;
        }

        int chosen = MeasureDecodeSplit(key, launch, values.ToArray(), counts[..all].ToArray(), counts[..count].IndexOf(formula.Splits));
        deep = chosen > DeepSplit;
        return AttentionSplitsOf(launch.Rows, launch.Positions, launch.Dim, deep ? chosen - DeepSplit : chosen);
    }

    /// <summary>
    /// The deep form's candidates beside the plain form's <paramref name="count"/> split counts at the start of
    /// <paramref name="counts"/>: each count again past them as <c>DeepSplit</c> + count (room for twice the counts); their
    /// number with the plain ones.
    /// </summary>
    internal static int DeepSplitCandidates(Span<int> counts, int count)
    {
        for (int i = 0; i < count; i++)
        {
            counts[count + i] = DeepSplit + counts[i];
        }

        return 2 * count;
    }

    /// <summary>
    /// The split counts decoding's splits are measured among for <paramref name="rows"/> rows over
    /// <paramref name="positions"/> positions of head size <paramref name="dim"/>: the counts of the ladder (1, 2, 3, 4, 6,
    /// … 64) and the formula's <paramref name="formula"/>, each as the shape's limits give it (<see cref="AttentionSplitsOf"/>),
    /// within <paramref name="mostY"/> (the device's grid), each once, ascending, into <paramref name="counts"/> (room for
    /// the ladder and one more); their number.
    /// </summary>
    internal static int DecodeSplitCandidates(int rows, int positions, int dim, int formula, int mostY, Span<int> counts)
    {
        int count = 0;
        for (int i = 0; i <= SplitLadder.Length; i++)
        {
            int splits = AttentionSplitsOf(rows, positions, dim, i < SplitLadder.Length ? SplitLadder[i] : formula).Splits;
            if (splits > mostY || counts[..count].Contains(splits))
            {
                continue;
            }

            int at = count++;
            while (at > 0 && counts[at - 1] > splits)
            {
                counts[at] = counts[at - 1];
                at--;
            }

            counts[at] = splits;
        }

        return count;
    }

    // Measures a split count among `candidates` (`formulaAt`: the formula's): decoding's each run over a full cache (the
    // position a scratch float of positions - steps, so every row reads the whole cache), over tables on the real tables;
    // writing y and the parts, which the chosen split's launch then writes again; a tie re-timed in the real pass (Tune's
    // inPass). Kept apart from DecodeSplit so its usual calls make no closure.
    private int MeasureDecodeSplit(TuneKey key, SplitLaunch launch, ulong[] values, int[] candidates, int formulaAt)
    {
        var full = launch.PositionArgument < 0 ? null : Allocate(1, zeroed: false);
        try
        {
            if (full is not null)
            {
                FillKernel(full, 1, Math.Max(0, launch.Positions - launch.Steps));
                values[launch.PositionArgument] = P(full);
            }

            return Tune(key, candidates, formulaAt, count =>
            {
                // A count past DeepSplit: that many splits less DeepSplit, the deep form's.
                bool deep = count > DeepSplit;
                var split = AttentionSplitsOf(launch.Rows, launch.Positions, launch.Dim, deep ? count - DeepSplit : count);
                values[launch.ChunkArgument] = U(split.Chunk);
                values[launch.ChunkArgument + 1] = U(split.Splits);
                LaunchAttention(deep ? launch.Deep! : launch.Function, launch.Merge, launch.Rows, launch.Positions, launch.Dim, split, values, launch.PartArgument, launch.Y,
                    launch.LogSumExp, launch.Layout);
            }, inPass: true);
        }
        finally
        {
            full?.Release();                                                     // reused in stream order
        }
    }

    // Launches an attention kernel over min(rows, the device's grid) × splits blocks with `values` (its part and counters
    // pointers at `partArgument` and after it filled in). With several splits, each row's last split block merges them in
    // split order (IDRAK_HIP_FINISH=block, the default: one launch), or attention_merge_f32 does over the parts into y
    // (laid out as `layout`: heads, rows, ybatch, yhead, yrow of the kernel) in a second launch; each labelled for the
    // profile.
    private void LaunchAttention(GcnFunction function, GcnFunction merge, int rows, int positions, int dim, (int Splits, int Chunk) split, Span<ulong> values,
        int partArgument, ulong y, ulong lse, (int Heads, int Rows, int YBatch, int YHead, int YRow) layout)
    {
        var part = split.Splits > 1 ? Allocate((int)((long)rows * split.Splits * (dim + 2)), zeroed: false) : null;
        bool lastBlock = part is not null && FinishByLastBlock;
        try
        {
            values[partArgument] = part is null ? 0UL : P(part);
            values[partArgument + 1] = lastBlock ? P(Counters(rows)) : 0UL;
            if (Profiling)
            {
                LabelNextLaunch(string.Create(CultureInfo.InvariantCulture, $"{function.Name} {rows}x{positions}x{dim}{(lastBlock ? $" split {split.Splits} (last block)" : "")}"),
                    Cost(function.Name).Flops * rows * (double)positions * dim + (lastBlock ? Cost(merge.Name).Flops * rows * (double)split.Splits * dim : 0));
            }

            uint grid = (uint)Math.Min(rows, DeviceLimits.MaxGridDimX);
            LaunchKernel(function, grid, (uint)split.Splits, values);
            if (part is not null && !lastBlock)
            {
                if (Profiling)
                {
                    LabelNextLaunch(string.Create(CultureInfo.InvariantCulture, $"{merge.Name} {rows}x{split.Splits}x{dim}"),
                        Cost(merge.Name).Flops * rows * (double)split.Splits * dim);
                }

                LaunchKernel(merge, grid, 1, P(part), y, lse, U(split.Splits), U(dim), U(layout.Heads), U(layout.Rows), U(layout.YBatch), U(layout.YHead),
                    U(layout.YRow), U(rows));
            }
        }
        finally
        {
            part?.Release();                                                     // reused in stream order
        }
    }

    // Attention over a cache up to the device position (attention_decode_f32), its split decoding's (DecodeSplit): false
    // when it cannot run here.
    // With `starts` (attention_rows_*, HipBackend.Decoding.cs), each row also from its sequence's start, headsPerRow heads a
    // packed row of the table. With `half` (attention_decode_h, HipBackend.Half.cs), a float16 cache's rows of dim / 2 words;
    // with `deep` too (a float16 cache's decoding, AttentionDecodeHalf: never a prompt's lane), attention_decode_h_deep
    // measured beside it in the split's choice.
    private bool CacheAttention(GcnKernelRef kernel, Storage q, Storage keys, Storage values, Storage position, Storage y,
        Storage? logSumExp, int heads, int rowsPerHead, int steps, int capacity, int dim, float scale, AttentionVariant variant, Storage? starts = null,
        int headsPerRow = 0, bool half = false, bool deep = false)
    {
        long rows = (long)heads * rowsPerHead;
        int rowWords = half ? dim / 2 : dim;
        if (!CacheAttentionFits(kernel, rows, steps, capacity, dim, rowWords) || AttentionKernel(kernel, dim) is not { } function || Gcn(Kernel.AttentionMergeF32) is not { } merge
            || SplitsFor((int)rows, capacity, dim) is not { } split)
        {
            return false;
        }

        if (rows <= 0)
        {
            return true;
        }

        Span<ulong> arguments = stackalloc ulong[23];
        int at = 0;
        arguments[at++] = P(q);
        arguments[at++] = P(keys);
        arguments[at++] = P(values);

        arguments[at++] = P(position);
        arguments[at++] = P(y);
        arguments[at++] = logSumExp is null ? 0UL : P(logSumExp);
        int partArgument = at;
        at += 2;                                                                 // part and counters (LaunchAttention's)
        if (starts is not null)
        {
            arguments[at++] = P(starts);
        }

        arguments[at++] = U(rowsPerHead);
        arguments[at++] = U(steps);
        arguments[at++] = U(capacity);
        arguments[at++] = U(dim);
        arguments[at++] = F(scale);

        arguments[at++] = U(Math.Max(0, variant.Window));
        arguments[at++] = F(variant.Softcap);
        int chunkArgument = at;
        arguments[at++] = U(split.Chunk);
        arguments[at++] = U(split.Splits);
        if (starts is not null)
        {
            arguments[at++] = U(headsPerRow);
        }

        arguments[at++] = U((int)rows);
        // A float16 cache's head of a multiple of 8 (rows of whole 16 bytes) up to 256: its deep form measured beside it
        // (attention.deep).
        var deepFunction = deep && half && ReferenceEquals(kernel, Kernel.AttentionDecodeH) && DeepOffered(dim) ? AttentionKernel(Kernel.AttentionDecodeHDeep, dim) : null;
        var launch = new SplitLaunch(function, merge, (int)rows, capacity, dim, steps, partArgument, 3, chunkArgument, P(y), logSumExp is null ? 0UL : P(logSumExp),
            (1, (int)rows, 0, 0, dim), deepFunction);
        split = DecodeSplit(DecodeSplitVariant(kernel.Name, variant, capacity, logSumExp is not null), launch, arguments[..at], split, out bool takesDeep);
        arguments[chunkArgument] = U(split.Chunk);
        arguments[chunkArgument + 1] = U(split.Splits);
        LaunchAttention(takesDeep && deepFunction is not null ? deepFunction : function, merge, (int)rows, capacity, dim, split, arguments[..at], partArgument, launch.Y,
            launch.LogSumExp, launch.Layout);
        return true;
    }

    // Whether a cache kernel takes `rows` rows over a cache of `capacity` rows of `rowWords` words: its kernels there (the
    // head size and the LDS: AttentionKernel), the steps and capacity, the rows and the offsets within 32 bits, and a split
    // within the device's grid.
    private bool CacheAttentionFits(GcnKernelRef kernel, long rows, int steps, int capacity, int dim, int rowWords) =>
        AttentionKernel(kernel, dim) is not null && Gcn(Kernel.AttentionMergeF32) is not null && steps > 0 && capacity > 0 && rows <= int.MaxValue
        && (long)capacity * rowWords * sizeof(float) < 1L << 32 && SplitsFor((int)rows, capacity, dim) is not null;

    /// <summary>
    /// Whether IDRAK_HIP_HIDE's "attention.tiled.h" leaves the tiled kernels over a float16 cache (attention_tiled_r{R}_h)
    /// out of a prompt's lanes: the float16 cache's prompts then decode with attention_decode_h, a block a row, as before
    /// (tests set it).
    /// </summary>
    internal static bool TiledHalfHidden { get; set; } = HideNames(Environment.GetEnvironmentVariable(HideVariable), "attention.tiled.h");

    /// <summary>
    /// Whether IDRAK_HIP_HIDE's "attention.tiled.stored" leaves the tiled kernels over a cache of stored rows
    /// (attention_tiled_r{R}_sb and _s8) out of its lanes: attention over such a cache causal from the position then runs
    /// its span kernel (attention_spans_sb, _s8), a block a row, as before (tests set it).
    /// </summary>
    internal static bool TiledStoredHidden { get; set; } = HideNames(Environment.GetEnvironmentVariable(HideVariable), "attention.tiled.stored");

    /// <summary>
    /// Whether IDRAK_HIP_HIDE's "attention.tiled.hs" leaves the float16 cache's split-rows tiled kernels
    /// (attention_tiled_r{R}_hs) out of a prompt's lanes: the _h lanes and attention_decode_h stay, as before (tests set it).
    /// </summary>
    internal static bool TiledHalfSplitHidden { get; set; } = HideNames(Environment.GetEnvironmentVariable(HideVariable), "attention.tiled.hs");

    /// <summary>
    /// The lanes of the float16 cache's split-rows tiled kernels: <see cref="SplitLaneBase"/> + R for attention_tiled_r{R}_hs
    /// (R = 2, 4 or 8), beside lane R for attention_tiled_r{R}_h.
    /// </summary>
    internal const int SplitLaneBase = 100;

    /// <summary>
    /// Whether a prompt's rows a block forced (IDRAK_HIP_ATTENTION_ROWS, <see cref="ForcedAttentionRows"/>) take the float16
    /// cache's split-rows kernel at those rows where its lane is offered (tests set it; the results are the same bits).
    /// </summary>
    internal static bool ForcedAttentionSplit { get; set; }

    // The rows a block a prompt lane takes (a split lane's R).
    private static int LaneRows(int lane) => lane > SplitLaneBase ? lane - SplitLaneBase : lane;

    /// <summary>
    /// Whether the tiled kernel of <paramref name="perBlock"/> rows a block over a cache of <paramref name="cache"/>'s rows
    /// takes this shape on a block of <paramref name="ldsPerBlock"/> bytes of LDS: rows a block within the rows of a head
    /// and the LDS, a head within its dimensions (even over 16-bit rows, a multiple of 4 over int8 rows), a cached head's
    /// bytes (dim floats a row, dim / 2 words, 1 + dim / 4, or by groups at most dim / 2: a group's 4 values at least) and
    /// the rows' floats within the kernels' 32-bit offsets.
    /// </summary>
    internal static bool TiledFits(int perBlock, int heads, int rowsPerHead, int steps, int capacity, int dim, int ldsPerBlock, GcnKernels.AttentionCache cache)
    {
        long rows = (long)heads * rowsPerHead;
        var (multiple, rowWords) = cache switch
        {
            GcnKernels.AttentionCache.Float32 => (1, dim),
            GcnKernels.AttentionCache.Codes8 => (4, 1 + dim / 4),
            GcnKernels.AttentionCache.Codes8Groups => (4, dim / 2),
            _ => (2, dim / 2),
        };
        return perBlock >= 2 && perBlock <= rowsPerHead && GcnKernels.AttentionTiledLdsBytes(perBlock) <= ldsPerBlock && dim >= 1 && dim <= GcnKernels.AttentionTiledMaxDim
               && dim % multiple == 0 && heads > 0 && steps > 0 && capacity > 0 && rows <= int.MaxValue
               && (long)capacity * rowWords * sizeof(float) < 1L << 32 && rows * dim < 1L << 31;
    }

    /// <summary>
    /// The lanes a prompt's shape over a cache of <paramref name="cache"/>'s rows is offered, into <paramref name="lanes"/>
    /// (room for seven), and their number: 1, the decoding kernel (over stored rows the span kernel) at a block a row, where
    /// <paramref name="decodes"/> (its kernel takes the shape); then 2, 4 and 8, the tiled kernel at that many rows a block,
    /// where it fits the shape (<see cref="TiledFits"/>) and IDRAK_HIP_HIDE does not leave it out: attention.tiled.h the
    /// float16 cache's (<see cref="TiledHalfHidden"/>), attention.tiled.stored the stored rows' (<see cref="TiledStoredHidden"/>);
    /// then, over a float16 cache with a head up to <see cref="GcnKernels.AttentionTiledSplitMaxDim"/>, the split-rows kernel
    /// at each of those rows a block (<see cref="SplitLaneBase"/> + R), unless attention.tiled.h or attention.tiled.hs
    /// (<see cref="TiledHalfSplitHidden"/>) leaves it out.
    /// </summary>
    internal static int PromptLanes(GcnKernels.AttentionCache cache, bool decodes, int heads, int rowsPerHead, int steps, int capacity, int dim, int ldsPerBlock,
        Span<int> lanes)
    {
        int count = 0;
        if (decodes)
        {
            lanes[count++] = 1;
        }

        bool hidden = cache switch
        {
            GcnKernels.AttentionCache.Float32 => false,
            GcnKernels.AttentionCache.Half16 => TiledHalfHidden,
            _ => TiledStoredHidden,
        };
        foreach (int perBlock in GcnKernels.AttentionTiledRows)
        {
            if (!hidden && TiledFits(perBlock, heads, rowsPerHead, steps, capacity, dim, ldsPerBlock, cache))
            {
                lanes[count++] = perBlock;
            }
        }

        if (cache == GcnKernels.AttentionCache.Half16 && !hidden && !TiledHalfSplitHidden && dim <= GcnKernels.AttentionTiledSplitMaxDim)
        {
            foreach (int perBlock in GcnKernels.AttentionTiledRows)
            {
                if (TiledFits(perBlock, heads, rowsPerHead, steps, capacity, dim, ldsPerBlock, cache))
                {
                    lanes[count++] = SplitLaneBase + perBlock;
                }
            }
        }

        return count;
    }

    // The tiled kernel of lane `lane` for this shape over a cache of `cache`'s rows (R rows a block, or a float16 cache's
    // split-rows kernel at SplitLaneBase + R), or null where it does not take it (TiledFits on the device's LDS, a split
    // lane's head past its dimensions or a cache not float16, the kernels unavailable).
    private GcnFunction? TiledKernel(int lane, int heads, int rowsPerHead, int steps, int capacity, int dim,
        GcnKernels.AttentionCache cache = GcnKernels.AttentionCache.Float32)
    {
        bool split = lane > SplitLaneBase;
        int perBlock = LaneRows(lane);
        return TiledFits(perBlock, heads, rowsPerHead, steps, capacity, dim, DeviceLimits.SharedMemoryPerBlock, cache)
               && (!split || (cache == GcnKernels.AttentionCache.Half16 && dim <= GcnKernels.AttentionTiledSplitMaxDim))
            ? Gcn((cache switch
            {
                GcnKernels.AttentionCache.Float32 => TiledKernels,
                GcnKernels.AttentionCache.Half16 => split ? TiledHalfSplitKernels : TiledHalfKernels,
                GcnKernels.AttentionCache.Brain16 => TiledBrainKernels,
                GcnKernels.AttentionCache.Codes8 => TiledCodesKernels,
                _ => TiledCodeGroupsKernels,
            })[perBlock switch
            {
                2 => 0,
                4 => 1,
                8 => 2,
                _ => throw new ArgumentOutOfRangeException(nameof(perBlock), perBlock, "the tiled attention takes 2, 4 or 8 rows a block"),
            }])
            : null;
    }

    // The lanes this device offers a prompt's shape over a cache of `cache`'s rows (PromptLanes, a tiled lane only where
    // its kernel is loaded; the stored rows' span kernel is the caller's, which refuses what it cannot take), into `lanes`
    // (room for seven); their number.
    private int OfferedLanes(GcnKernels.AttentionCache cache, int heads, int rowsPerHead, int steps, int capacity, int dim, Span<int> lanes)
    {
        long rows = (long)heads * rowsPerHead;
        bool decodes = cache switch
        {
            GcnKernels.AttentionCache.Float32 => CacheAttentionFits(Kernel.AttentionDecodeF32, rows, steps, capacity, dim, dim),
            GcnKernels.AttentionCache.Half16 => CacheAttentionFits(Kernel.AttentionDecodeH, rows, steps, capacity, dim, dim / 2),
            _ => true,
        };
        int count = PromptLanes(cache, decodes, heads, rowsPerHead, steps, capacity, dim, DeviceLimits.SharedMemoryPerBlock, lanes), kept = 0;
        for (int i = 0; i < count; i++)
        {
            if (lanes[i] < 2 || TiledKernel(lanes[i], heads, rowsPerHead, steps, capacity, dim, cache) is not null)
            {
                lanes[kept++] = lanes[i];
            }
        }

        return kept;
    }

    // The variant of a prompt lane's key (TuneOp.AttentionPath; PrefersComposedAttention's is 0).
    private const int PromptLaneVariant = 200;

    /// <summary>
    /// A prompt lane's key (TuneOp.AttentionPath, variant 200): the heads, the rows of a head's class, the capacity's class,
    /// the head size, and whether a log-sum-exp is written (1), a window shorter than the capacity read (2), the scores
    /// capped (4), the cache's rows (8 float16, 16 bfloat16, 24 int8 after their scale, 24 + 64 int8 after a scale a group;
    /// 0 float32), and whether the float16 cache's split-rows lanes are among those offered (32), so a choice made without
    /// them is not read for them.
    /// </summary>
    internal static TuneKey PromptLaneKey(int heads, int rowsPerHead, int capacity, int dim, bool logSumExp, AttentionVariant variant,
        GcnKernels.AttentionCache cache = GcnKernels.AttentionCache.Float32, bool split = false) =>
        new(TuneOp.AttentionPath, PromptLaneVariant, heads, TuneSizes.Class(rowsPerHead), TuneSizes.Class(capacity), dim,
            (logSumExp ? 1 : 0) | (variant.Window > 0 && variant.Window < capacity ? 2 : 0) | (variant.Softcap > 0 ? 4 : 0)
            | (cache == GcnKernels.AttentionCache.Codes8Groups ? 24 | 64 : 8 * (int)cache) | (split ? 32 : 0));

    // A cache of stored rows' span kernel as a prompt's lane 1 (CacheSpans' kernel, the rows' name and their words).
    private readonly record struct SpansLane(GcnKernelRef Kernel, string What, int Words);

    // A prompt's lane for this shape among the `lanes` offered (OfferedLanes; over a cache of `cache`'s rows): R (2, 4 or
    // 8) the tiled kernel at R rows a block, SplitLaneBase + R the float16 cache's split-rows kernel at R, 1 the decoding
    // kernel (over stored rows their span kernel, `spans`) at a block a row. IDRAK_HIP_ATTENTION_ROWS's rows where it is
    // set (within the device's LDS, the tiled kernel only where one split takes the keys, as before); else measured among
    // the lanes (PromptLaneKey, the tie rule's, a tie re-timed in the pass), read without allocating once known; the
    // formula's while nothing can be measured: the tiled kernel at the most rows a block where one split takes the keys
    // (never a split-rows lane: unmeasured, the choice is as before), else the decoding kernel.
    private int PromptLane(GcnKernels.AttentionCache cache, ReadOnlySpan<int> lanes, Storage q, Storage keys, Storage values, Storage position, Storage y,
        Storage? logSumExp, int heads, int rowsPerHead, int steps, int capacity, int dim, float scale, AttentionVariant variant, SpansLane spans = default)
    {
        long rows = (long)heads * rowsPerHead;
        bool oneSplit = rows <= int.MaxValue && SplitsFor((int)rows, capacity, dim) is { Splits: 1 };
        if (ForcedAttentionRows is int forced)
        {
            int perBlock = AttentionTiledRowsFor(rowsPerHead, DeviceLimits.SharedMemoryPerBlock, forced);
            return perBlock < 2 || !oneSplit ? 1 : ForcedAttentionSplit && lanes.Contains(SplitLaneBase + perBlock) ? SplitLaneBase + perBlock : perBlock;
        }

        int count = lanes.Length, plain = 0;
        bool split = false;
        foreach (int lane in lanes)
        {
            split |= lane > SplitLaneBase;
            plain = lane < SplitLaneBase ? Math.Max(plain, lane) : plain;
        }

        int formula = plain >= 2 && oneSplit ? plain : 1;
        if (count <= 1 || !Autotune)
        {
            return count == 1 ? lanes[0] : formula;
        }

        var key = PromptLaneKey(heads, rowsPerHead, capacity, dim, logSumExp is not null, variant, cache, split);
        if (Tuning.TryKnown(key, lanes, out int known, Turn))
        {
            return known;
        }

        int formulaAt = lanes.IndexOf(formula);
        return CanMeasure && formulaAt >= 0
            ? MeasurePromptLane(cache, spans, key, lanes.ToArray(), formulaAt, q, keys, values, position, y, logSumExp, heads, rowsPerHead, steps, capacity, dim, scale,
                variant)
            : formula;
    }

    // Measures a prompt's lane among `lanes` (`formulaAt`: the formula's), each run on the call's own inputs, writing y
    // (and the log-sum-exp), which the chosen lane then writes again; the decoding lane (over stored rows the span kernel)
    // at its split as it stands (known, or the formula's: a measurement starts none inside another). Kept apart from
    // PromptLane so its usual calls make no closure.
    private int MeasurePromptLane(GcnKernels.AttentionCache cache, SpansLane spans, TuneKey key, int[] lanes, int formulaAt, Storage q, Storage keys, Storage values,
        Storage position, Storage y, Storage? logSumExp, int heads, int rowsPerHead, int steps, int capacity, int dim, float scale, AttentionVariant variant) =>
        Tune(key, lanes, formulaAt, lane =>
        {
            if (lane >= 2 && TiledKernel(lane, heads, rowsPerHead, steps, capacity, dim, cache) is { } tiled)
            {
                LaunchTiled(tiled, lane, q, keys, values, position, y, logSumExp, heads, rowsPerHead, steps, capacity, dim, scale, variant,
                    cache == GcnKernels.AttentionCache.Codes8Groups ? spans.Words : 0);
            }
            else if (cache is GcnKernels.AttentionCache.Brain16 or GcnKernels.AttentionCache.Codes8 or GcnKernels.AttentionCache.Codes8Groups)
            {
                CacheSpans(spans.Kernel, spans.What, spans.Words, q, keys, values, null, null, position, null, y, heads, heads, 1, rowsPerHead, steps, capacity, dim, 1, 0,
                    scale, variant);
            }
            else
            {
                bool half = cache == GcnKernels.AttentionCache.Half16;
                CacheAttention(half ? Kernel.AttentionDecodeH : Kernel.AttentionDecodeF32, q, keys, values, position, y, logSumExp, heads, rowsPerHead, steps, capacity,
                    dim, scale, variant, half: half);
            }
        }, inPass: true);

    // The tiled kernel of lane `lane` (TiledKernel's: R rows a block, a split lane's R), its blocks a head's rows in turn;
    // `rowWords` the rows' words where the kernel takes them (attention_tiled_r{R}_s8g; 0 for the others).
    private void LaunchTiled(GcnFunction function, int lane, Storage q, Storage keys, Storage values, Storage position, Storage y, Storage? logSumExp, int heads,
        int rowsPerHead, int steps, int capacity, int dim, float scale, AttentionVariant variant, int rowWords = 0)
    {
        long rows = (long)heads * rowsPerHead;
        int perBlock = LaneRows(lane);
        int blocksPerHead = (rowsPerHead + perBlock - 1) / perBlock, blocks = heads * blocksPerHead;
        if (Profiling)
        {
            LabelNextLaunch(string.Create(CultureInfo.InvariantCulture, $"{function.Name} {rows}x{capacity}x{dim}"), Cost(function.Name).Flops * rows * (double)capacity * dim);
        }

        uint grid = (uint)Math.Min(blocks, DeviceLimits.MaxGridDimX);
        ulong output = logSumExp is null ? 0UL : P(logSumExp);
        if (rowWords > 0)
        {
            LaunchKernel(function, grid, 1, P(q), P(keys), P(values), P(position), P(y), output, U(rowsPerHead), U(steps), U(capacity), U(dim), F(scale),
                U(Math.Max(0, variant.Window)), F(variant.Softcap), U(blocksPerHead), U(rowWords), U(blocks));
            return;
        }

        LaunchKernel(function, grid, 1, P(q), P(keys), P(values), P(position), P(y), output,
            U(rowsPerHead), U(steps), U(capacity), U(dim), F(scale), U(Math.Max(0, variant.Window)), F(variant.Softcap), U(blocksPerHead), U(blocks));
    }

    // Attention over key ranges (attention_spans_f32) with the layouts of AttentionSpans (batch 1) or its strided form:
    // false when it cannot run here (the host's).
    private bool SpanAttention(ulong q, ulong keys, ulong values, Storage starts, Storage ends, Storage y, Storage? logSumExp, int batch, int heads, int kvHeads,
        int headsPerTable, int rows, int keyRows, int dim, float scale, float softcap, (int Batch, int Head, int Row) qLayout, (int Batch, int Head, int Row) kLayout,
        (int Batch, int Head, int Row) yLayout)
    {
        long all = (long)batch * heads * rows;
        if (AttentionKernel(Kernel.AttentionSpansF32, dim) is not { } function || Gcn(Kernel.AttentionMergeF32) is not { } merge || heads <= 0 || kvHeads <= 0
            || heads % kvHeads != 0 || headsPerTable <= 0 || rows <= 0 || keyRows < 0 || all > int.MaxValue
            || (long)keyRows * kLayout.Row * sizeof(float) >= 1L << 32 || SplitsFor((int)all, keyRows, dim) is not { } split)
        {
            return false;
        }

        if (all == 0)
        {
            return true;
        }

        Span<ulong> arguments =
        [
            q, keys, values, P(starts), P(ends), P(y), logSumExp is null ? 0UL : P(logSumExp), 0UL, 0UL,
            U(heads), U(heads / kvHeads), U(headsPerTable), U(rows), U(keyRows), U(dim), F(scale), F(softcap), U(split.Chunk), U(split.Splits),
            U(qLayout.Batch), U(qLayout.Head), U(qLayout.Row), U(kLayout.Batch), U(kLayout.Head), U(kLayout.Row), U(yLayout.Batch), U(yLayout.Head), U(yLayout.Row),
            U((int)all),
        ];
        const int ChunkArgument = 17;                                            // the chunk, then the split count
        var launch = new SplitLaunch(function, merge, (int)all, keyRows, dim, 1, 7, -1, ChunkArgument, P(y), logSumExp is null ? 0UL : P(logSumExp),
            (heads, rows, yLayout.Batch, yLayout.Head, yLayout.Row));
        split = DecodeSplit(DecodeSplitVariant("attention_spans_f32", default, keyRows, logSumExp is not null, tables: true), launch, arguments, split);
        arguments[ChunkArgument] = U(split.Chunk);
        arguments[ChunkArgument + 1] = U(split.Splits);
        LaunchAttention(function, merge, (int)all, keyRows, dim, split, arguments, 7, launch.Y, launch.LogSumExp, launch.Layout);
        return true;
    }

    public override void AttentionDecodeKernel(Storage q, Storage keys, Storage values, Storage position, Storage y, int heads, int rowsPerHead,
        int steps, int capacity, int dim, float scale, AttentionVariant variant = default)
    {
        if (!CacheAttention(Kernel.AttentionDecodeF32, q, keys, values, position, y, null, heads, rowsPerHead, steps, capacity, dim, scale, variant))
        {
            base.AttentionDecodeKernel(q, keys, values, position, y, heads, rowsPerHead, steps, capacity, dim, scale, variant);
        }
    }

    // The tiled form: R rows of a head a block sharing each key and value tile (attention_tiled_r{R}_f32), or the decoding
    // kernel, a block a row, as the prompt's lane says (PromptLane: measured, or IDRAK_HIP_ATTENTION_ROWS's). Where
    // neither takes it (a head past the kernels' dimensions, a block without their LDS, offsets past 32 bits): without a
    // log-sum-exp the decoding path, with one (training) the host's tiled pass, never a missing kernel.
    public override void AttentionTiledKernel(Storage q, Storage keys, Storage values, Storage position, Storage y, Storage? logSumExp, int heads,
        int rowsPerHead, int steps, int capacity, int dim, float scale, AttentionVariant variant = default)
    {
        Span<int> lanes = stackalloc int[2 * GcnKernels.AttentionTiledRows.Length + 1];
        int offered = OfferedLanes(GcnKernels.AttentionCache.Float32, heads, rowsPerHead, steps, capacity, dim, lanes);
        int lane = PromptLane(GcnKernels.AttentionCache.Float32, lanes[..offered], q, keys, values, position, y, logSumExp, heads, rowsPerHead, steps, capacity, dim,
            scale, variant);
        if (lane >= 2 && TiledKernel(lane, heads, rowsPerHead, steps, capacity, dim) is { } tiled)
        {
            LaunchTiled(tiled, lane, q, keys, values, position, y, logSumExp, heads, rowsPerHead, steps, capacity, dim, scale, variant);
            return;
        }

        if (CacheAttention(Kernel.AttentionDecodeF32, q, keys, values, position, y, logSumExp, heads, rowsPerHead, steps, capacity, dim, scale, variant))
        {
            return;
        }

        if (logSumExp is null)
        {
            base.AttentionTiledKernel(q, keys, values, position, y, logSumExp, heads, rowsPerHead, steps, capacity, dim, scale, variant);
            return;
        }

        using var h = new HostCall(this, Idrak.Abstraction.Operations.Ops.AttentionTiled);
        Idrak.Abstraction.Devices.Cpu.CpuBackend.Instance.AttentionTiled(h[q], h[keys], h[values], h[position], h[y], h[logSumExp], heads, rowsPerHead, steps, capacity,
            dim, scale, variant);
    }

    // A prompt over a float16 cache (IHalfKeyValueBackend.AttentionTiledHalf, HipBackend.Half.cs): R rows of a head a block
    // sharing each tile of the cache's words (attention_tiled_r{R}_h), or attention_decode_h, a block a row, as the
    // prompt's lane says (PromptLane's float16 form: measured, or IDRAK_HIP_ATTENTION_ROWS's). False where no tiled kernel
    // takes the shape (a head odd or past their dimensions, a block without their LDS, offsets past 32 bits, the kernels
    // unavailable, IDRAK_HIP_HIDE's attention.tiled.h) or the output is written token-major: the caller then decodes over
    // the cache, as it did before these kernels.
    private bool TiledHalf(Storage q, Storage keys, Storage values, Storage position, Storage y, int heads, int rowsPerHead, int steps, int capacity, int dim,
        float scale, AttentionVariant variant)
    {
        Span<int> lanes = stackalloc int[2 * GcnKernels.AttentionTiledRows.Length + 1];
        int offered = variant.Merged > 0 ? 0 : OfferedLanes(GcnKernels.AttentionCache.Half16, heads, rowsPerHead, steps, capacity, dim, lanes);
        if (offered == 0 || lanes[offered - 1] < 2)
        {
            return false;
        }

        int lane = PromptLane(GcnKernels.AttentionCache.Half16, lanes[..offered], q, keys, values, position, y, null, heads, rowsPerHead, steps, capacity, dim, scale,
            variant);
        if (lane >= 2 && TiledKernel(lane, heads, rowsPerHead, steps, capacity, dim, GcnKernels.AttentionCache.Half16) is { } tiled)
        {
            LaunchTiled(tiled, lane, q, keys, values, position, y, null, heads, rowsPerHead, steps, capacity, dim, scale, variant);
            return true;
        }

        return CacheAttention(Kernel.AttentionDecodeH, q, keys, values, position, y, null, heads, rowsPerHead, steps, capacity, dim, scale, variant, half: true);
    }

    public override void AttentionSpansKernel(Storage q, Storage keys, Storage values, Storage starts, Storage ends, Storage y, Storage? logSumExp, int heads,
        int kvHeads, int headsPerTable, int rows, int keyRows, int dim, float scale, AttentionVariant variant = default)
    {
        int block = rows * dim;
        if (!SpanAttention(P(q), P(keys), P(values), starts, ends, y, logSumExp, 1, heads, kvHeads, headsPerTable, rows, keyRows, dim, scale, variant.Softcap,
                (0, block, dim), (0, keyRows * dim, dim), (0, block, dim)))
        {
            base.AttentionSpansKernel(q, keys, values, starts, ends, y, logSumExp, heads, kvHeads, headsPerTable, rows, keyRows, dim, scale, variant);
        }
    }

    // In place over the packed rows: the query, key and value heads read at their strides, no copies (the base copies the
    // heads out and back).
    public override void AttentionSpansStridedKernel(Storage q, long qOffset, Storage k, long kOffset, Storage v, long vOffset, int qRow, int kRow,
        Storage starts, Storage ends, Storage y, int batch, int heads, int kvHeads, int headsPerTable, int rows, int dim, float scale)
    {
        long qBatch = (long)rows * qRow, kBatch = (long)rows * kRow, yBatch = (long)rows * heads * dim;
        if (batch <= 0 || qOffset < 0 || kOffset < 0 || vOffset < 0 || Math.Max(qBatch, Math.Max(kBatch, yBatch)) > int.MaxValue || (long)heads * dim > int.MaxValue
            || !SpanAttention(P(q) + (ulong)qOffset * sizeof(float), P(k) + (ulong)kOffset * sizeof(float), P(v) + (ulong)vOffset * sizeof(float), starts, ends, y,
                null, batch, heads, kvHeads, headsPerTable, rows, rows, dim, scale, 0f, ((int)qBatch, dim, qRow), ((int)kBatch, dim, kRow),
                ((int)yBatch, dim, heads * dim)))
        {
            base.AttentionSpansStridedKernel(q, qOffset, k, kOffset, v, vOffset, qRow, kRow, starts, ends, y, batch, heads, kvHeads, headsPerTable, rows, dim, scale);
        }
    }

    // ---- The backward passes (plan 35, G5b) -------------------------------------------------------------------------

    // An attention backward kernel for head size dim, or null: the kernels unavailable, a head past the kernels' slots, or
    // a block that may not have their LDS (the device's reported limit, rule 84).
    private GcnFunction? AttentionBackwardKernel(GcnKernelRef kernel, int dim) =>
        dim >= 1 && dim <= GcnKernels.AttentionMaxDim && GcnKernels.AttentionBackwardLdsBytes <= DeviceLimits.SharedMemoryPerBlock ? Gcn(kernel) : null;

    // Δ = dout · output per row (attn_bwd_d_f32); the transposed copies the kernels' dot products read coalesced (q and
    // dout per query head as [dim, rows], keys and values per key/value head as [dim, positions]: permute_f32, one pass
    // each, rule 83); then dk and dv (a block a key position, the rows that cannot see it skipped) and dq (a block a query
    // row), each labelled for the profile; the work counted over every row and position (the causal half included: an
    // upper bound).
    private void AttentionBackward(GcnFunction delta, GcnFunction keys, GcnFunction queries, int rows, int keyBlocks, int positions, int dim, Storage output,
        Storage dOutput, Span<ulong> arguments, int deltaArgument, int transposedArgument, (Storage Q, Storage K, Storage V, int Heads, int Rows, int KvHeads, int KvRows) layout)
    {
        var d = Allocate(rows, zeroed: false);
        var qt = Allocate(layout.Heads * layout.Rows * dim, zeroed: false);
        var dt = Allocate(layout.Heads * layout.Rows * dim, zeroed: false);
        var kt = Allocate(layout.KvHeads * layout.KvRows * dim, zeroed: false);
        var vt = Allocate(layout.KvHeads * layout.KvRows * dim, zeroed: false);
        try
        {
            LaunchLabelled(delta, BlocksFor(rows, delta.Block), 1, string.Create(CultureInfo.InvariantCulture, $"{rows}x{dim}"),
                Cost(delta.Name).Flops * rows * dim, P(output), P(dOutput), P(d), U(dim), U(rows));   // a work-item a row (CUDA's)
            int[] queryShape = [layout.Heads, dim, layout.Rows], queryStrides = [layout.Rows * dim, 1, dim];
            int[] keyShape = [layout.KvHeads, dim, layout.KvRows], keyStrides = [layout.KvRows * dim, 1, dim];
            PermuteKernel(layout.Q, qt, queryShape, queryStrides, accumulate: false);
            PermuteKernel(dOutput, dt, queryShape, queryStrides, accumulate: false);
            PermuteKernel(layout.K, kt, keyShape, keyStrides, accumulate: false);
            PermuteKernel(layout.V, vt, keyShape, keyStrides, accumulate: false);
            arguments[deltaArgument] = P(d);
            (arguments[transposedArgument], arguments[transposedArgument + 1], arguments[transposedArgument + 2], arguments[transposedArgument + 3]) = (P(qt), P(dt), P(kt), P(vt));
            double work = (double)rows * positions * dim;
            string shape = string.Create(CultureInfo.InvariantCulture, $"{rows}x{positions}x{dim}");
            arguments[^1] = U(keyBlocks);
            if (Profiling)
            {
                LabelNextLaunch(string.Create(CultureInfo.InvariantCulture, $"{keys.Name} {shape}"), Cost(keys.Name).Flops * work);
            }

            LaunchKernel(keys, (uint)Math.Min(keyBlocks, DeviceLimits.MaxGridDimX), 1, arguments);
            arguments[^1] = U(rows);
            if (Profiling)
            {
                LabelNextLaunch(string.Create(CultureInfo.InvariantCulture, $"{queries.Name} {shape}"), Cost(queries.Name).Flops * work);
            }

            LaunchKernel(queries, (uint)Math.Min(rows, DeviceLimits.MaxGridDimX), 1, arguments);
        }
        finally
        {
            d.Release();                                                         // reused in stream order
            qt.Release();
            dt.Release();
            kt.Release();
            vt.Release();
        }
    }

    public override void AttentionTiledBackwardKernel(Storage q, Storage keys, Storage values, Storage output, Storage logSumExp, Storage dOutput,
        Storage dq, Storage dkeys, Storage dvalues, int heads, int rowsPerHead, int steps, int capacity, int dim, float scale, AttentionVariant variant = default)
    {
        long rows = (long)heads * rowsPerHead, positions = (long)heads * capacity;
        if (AttentionBackwardKernel(Kernel.AttnBwdQF32, dim) is not { } queries || AttentionBackwardKernel(Kernel.AttnBwdKvF32, dim) is not { } keyKernel
            || Gcn(Kernel.AttnBwdDF32) is not { } delta || heads <= 0 || rowsPerHead <= 0 || steps <= 0 || capacity <= 0 || rows > int.MaxValue || positions > int.MaxValue
            || rows * dim >= 1L << 30 || positions * dim >= 1L << 30)
        {
            base.AttentionTiledBackwardKernel(q, keys, values, output, logSumExp, dOutput, dq, dkeys, dvalues, heads, rowsPerHead, steps, capacity, dim, scale, variant);
            return;
        }

        Span<ulong> arguments =
        [
            P(q), P(keys), P(values), P(dOutput), P(logSumExp), 0UL, P(dq), P(dkeys), P(dvalues), 0UL, 0UL, 0UL, 0UL,
            U(rowsPerHead), U(steps), U(capacity), U(dim), F(scale), U(Math.Max(0, variant.Window)), F(variant.Softcap), 0UL,
        ];
        AttentionBackward(delta, keyKernel, queries, (int)rows, (int)positions, capacity, dim, output, dOutput, arguments, 5, 9,
            (q, keys, values, heads, rowsPerHead, heads, capacity));
    }

    public override void AttentionSpansBackwardKernel(Storage q, Storage keys, Storage values, Storage starts, Storage ends, Storage output, Storage logSumExp,
        Storage dOutput, Storage dq, Storage dkeys, Storage dvalues, int heads, int kvHeads, int headsPerTable, int rows, int keyRows, int dim, float scale,
        AttentionVariant variant = default)
    {
        long all = (long)heads * rows, positions = (long)kvHeads * keyRows;
        if (AttentionBackwardKernel(Kernel.AttnSpansBwdQF32, dim) is not { } queries || AttentionBackwardKernel(Kernel.AttnSpansBwdKvF32, dim) is not { } keyKernel
            || Gcn(Kernel.AttnBwdDF32) is not { } delta || kvHeads <= 0 || headsPerTable <= 0 || heads <= 0 || heads % kvHeads != 0 || heads % headsPerTable != 0
            || all > int.MaxValue || positions > int.MaxValue || all * dim >= 1L << 30 || positions * dim >= 1L << 30)
        {
            base.AttentionSpansBackwardKernel(q, keys, values, starts, ends, output, logSumExp, dOutput, dq, dkeys, dvalues, heads, kvHeads, headsPerTable, rows,
                keyRows, dim, scale, variant);
            return;
        }

        if (rows <= 0 || keyRows <= 0)
        {
            return;
        }

        Span<ulong> arguments =
        [
            P(q), P(keys), P(values), P(starts), P(ends), P(dOutput), P(logSumExp), 0UL, P(dq), P(dkeys), P(dvalues), 0UL, 0UL, 0UL, 0UL,
            U(rows), U(keyRows), U(dim), F(scale), U(heads / kvHeads), U(headsPerTable), F(variant.Softcap), U(heads), 0UL,
        ];
        AttentionBackward(delta, keyKernel, queries, (int)all, (int)positions, keyRows, dim, output, dOutput, arguments, 7, 11,
            (q, keys, values, heads, rows, kvHeads, keyRows));
    }

    // The gradient of attention over packed sequences (ISegmentedAttentionBackend, HipBackend.Decoding.cs): each row's range
    // of keys written on the device as the forward pass writes it (segment_spans_f32: from its sequence's start, raised to
    // the window's first position, to itself), then the spans' gradient over those ranges with the keys and values [heads,
    // steps, dim] (attn_spans_bwd_kv_f32 and attn_spans_bwd_q_f32; the host's where they cannot take the head size), adding
    // into dq, dkeys and dvalues as the CPU's does; false where the ranges cannot be written here (the forward pass's own
    // refusals).
    private bool SegmentedBackward(Storage q, Storage keys, Storage values, Storage output, Storage logSumExp, Storage dOutput, Storage dq, Storage dkeys,
        Storage dvalues, Storage starts, int heads, int headsPerRow, int rowsPerHead, int steps, int dim, float scale, AttentionVariant variant)
    {
        if (heads <= 0 || rowsPerHead <= 0 || dim <= 0)
        {
            return true;                                                         // nothing to add, as the CPU's
        }

        long count = headsPerRow > 0 ? (long)heads / headsPerRow * rowsPerHead : 0;
        if (count <= 0 || heads % headsPerRow != 0 || steps <= 0 || !ShapeFits(count, (long)heads * rowsPerHead * dim, (long)heads * steps * dim)
            || ShapeKernel(Kernel.SegmentSpansF32) is not { } spans)
        {
            return false;
        }

        var begins = Allocate((int)count, zeroed: false);
        var ends = Allocate((int)count, zeroed: false);
        try
        {
            LaunchShape(spans, (int)count, 0, P(starts), P(begins), P(ends), U(rowsPerHead), U(steps), U(Math.Max(0, variant.Window)), U((int)count));
            AttentionSpansBackwardKernel(q, keys, values, begins, ends, output, logSumExp, dOutput, dq, dkeys, dvalues, heads, heads, headsPerRow, rowsPerHead, steps,
                dim, scale, variant);
        }
        finally
        {
            begins.Release();                                                    // reused in stream order
            ends.Release();
        }

        return true;
    }
}
