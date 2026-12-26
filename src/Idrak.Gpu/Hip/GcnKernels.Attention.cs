// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Gpu.Hip;

// HIP's attention kernels in GCN (plan 35, G4b), with CUDA's names where CUDA has the kernel (PtxKernels.Rows.cs,
// .Spans.cs) and the CPU backend's results (CpuBackend.CacheAttention.cs, .Spans.cs) within
// the device-against-CPU tolerance.
//
// One kernel shape serves every attention over a range of keys: decoding and the tiled form over a key/value cache
// (float32: attention_decode_f32; the rows' range is the cache up to the device position, from the
// window's start) and attention over key ranges read from the device (attention_spans_f32: grouped heads, tables of
// ranges, and any row strides, so the strided form of a self-attention layer reads its packed projections in place).
// A block of RowThreads (four waves, declared) takes one query row and one split of its keys (grid y), walking the rows
// grid-stride (grid x). Its query row goes to LDS once; then tiles of 256 keys in order: each thread scores one key (a
// dot product over the head, the query read from LDS, four dimensions a step with four loads in flight), the block's
// maximum and sum come from RowWriter's fixed tree (rule 86), the running maximum, sum and the thread's accumulators are
// rescaled by e^(old - new) (an online softmax), the tile's weights go to LDS and each thread adds the tile's weighted
// values for its dimensions (d = tid + 256 k, k < 4: head sizes up to AttentionMaxDim) in key order, reading the values
// coalesced. So a row's result depends only on its range and the split's positions: the same bits on any grid and any
// device (no atomics).
//
// Splits (decoding's few rows over a long cache, rule 81): split s takes the positions [s · chunk, s · chunk + chunk)
// of the row's range, chunk a multiple of the tile chosen by the backend from the shapes only. With one split a block
// writes the row's output (and its log-sum-exp, the natural log of Σ e^score, when lse is not 0; -∞ and zeros for an
// empty range); with several it writes (max, sum, accumulators) to part[row, split], and the row's last split block,
// counted in counters[row] (GcnKernels.Finish.cs: the counter only signals and resets itself), merges the splits in
// split order (attention_merge_f32's body: one launch, as CUDA's last-block merge). With counters 0, attention_merge_f32
// merges them in a second launch (IDRAK_HIP_FINISH=launch).
//
// For the profile's labels and --bench-hip's rates (HipBackend.Cost): each kernel, its arguments (pointers, then 32-bit
// values, the float ones as their bits, in this order; PackArguments packs them; a pointer of 0 for lse skips it), its
// launch, and its floating-point operations and global-memory bytes per unit of work (an exp or a reciprocal counted as
// one operation; the per-key softmax work, a few operations, left out):
//
// | Kernel                | Arguments                                                                                   | Launch (blocks of 256)            | Unit                     | Flops | Bytes |
// |-----------------------|---------------------------------------------------------------------------------------------|-----------------------------------|--------------------------|-------|-------|
// | attention_decode_f32  | q, keys, values, pos, y, lse, part, counters; rph, steps, cap, dim, scale, window, softcap, chunk, splits, n | rows (or fewer) x splits | row x position x dim | 4 | 8 |
// | attention_spans_f32   | q, keys, values, starts, ends, y, lse, part, counters; heads, group, hpt, rows, keyrows, dim, scale, softcap, chunk, splits, qbatch, qhead, qrow, kbatch, khead, krow, ybatch, yhead, yrow, n | rows x splits | row x key x dim | 4 | 8 |
// | attention_merge_f32   | part, y, lse; splits, dim, heads, rows, ybatch, yhead, yrow, n                              | rows (or fewer)                   | row x split x dim        | 3     | 4     |
//
// attention_decode_f32: n = heads · rph query rows, row r of head r / rph sees positions [begin, end) with end = min(pos +
// (r mod rph) mod steps, cap - 1) + 1 and begin = end - window (0 without a window); keys and values [heads, cap, dim]
// (float32); a soft-cap (softcap > 0) maps each scaled score s to softcap · tanh(s /
// softcap). attention_spans_f32: n = batch · heads · rows, query head H = b · heads + h at row i reads its range from
// starts and ends[(H / hpt) · rows + i] (clamped to [0, keyrows]) and key/value head g = h / group; the query row is at
// q[b · qbatch + h · qhead + i · qrow], key c at keys[b · kbatch + g · khead + c · krow], the output at y[b · ybatch + h ·
// yhead + i · yrow], the log-sum-exp at lse[H · rows + i] (all in floats). attention_merge_f32 writes y the same way.
// Byte offsets within a key/value head are 32-bit (the backend checks), the others 64-bit.
internal static partial class GcnKernels
{
    /// <summary>The largest head size the attention kernels take: four dimensions a thread of the block.</summary>
    internal const int AttentionMaxDim = 1024;

    /// <summary>Keys an attention tile scores together: one a thread of the block.</summary>
    internal const int AttentionTile = RowThreads;

    /// <summary>The most splits of a row's keys (attention_merge_f32 adds them in order).</summary>
    internal const int AttentionMostSplits = 64;

    // Dimensions a thread holds: d = tid + 256 k for k below this.
    private const int AttentionSlots = AttentionMaxDim / RowThreads;

    /// <summary>
    /// The LDS an attention block declares: the reductions' two areas (2,048 bytes), a tile's weights (1,024) and the
    /// query row (4 · <see cref="AttentionMaxDim"/>). The backend runs the kernels only where a block may have this much.
    /// </summary>
    internal const int AttentionLdsBytes = 2 * 1024 + 4 * AttentionTile + 4 * AttentionMaxDim;

    /// <summary>The attention kernels, in the order they join <see cref="All"/>.</summary>
    internal static IReadOnlyList<GcnKernelSource> Attention { get; } =
    [
        AttentionRows("attention_decode_f32", spans: false),
        AttentionRows("attention_spans_f32", spans: true),
        AttentionRows("attention_decode_h", spans: false, cache: AttentionCache.Half16),
        AttentionRows(AttentionDecodeDeepName, spans: false, cache: AttentionCache.Half16, deep: true),
        AttentionRows("attention_spans_h", spans: true, cache: AttentionCache.Half16),
        AttentionRows("attention_spans_sb", spans: true, cache: AttentionCache.Brain16),
        AttentionRows("attention_spans_s8", spans: true, cache: AttentionCache.Codes8),
        AttentionRows("attention_spans_s8g", spans: true, cache: AttentionCache.Codes8Groups),
        AttentionMerge(),
        AttentionTiled(2),
        AttentionTiled(4),
        AttentionTiled(8),
        AttentionTiled(2, AttentionCache.Half16),
        AttentionTiled(4, AttentionCache.Half16),
        AttentionTiled(8, AttentionCache.Half16),
        AttentionTiled(2, AttentionCache.Half16, split: true),
        AttentionTiled(4, AttentionCache.Half16, split: true),
        AttentionTiled(8, AttentionCache.Half16, split: true),
        AttentionTiled(2, AttentionCache.Brain16),
        AttentionTiled(4, AttentionCache.Brain16),
        AttentionTiled(8, AttentionCache.Brain16),
        AttentionTiled(2, AttentionCache.Codes8),
        AttentionTiled(4, AttentionCache.Codes8),
        AttentionTiled(8, AttentionCache.Codes8),
        AttentionTiled(2, AttentionCache.Codes8Groups),
        AttentionTiled(4, AttentionCache.Codes8Groups),
        AttentionTiled(8, AttentionCache.Codes8Groups),
    ];

    /// <summary>
    /// attention_decode_h with its loads deep (AttentionRows' deep): a key's dimensions 32 a batch (four 16-byte loads in
    /// flight before their products), the values 16 keys a batch, the rest as attention_decode_h takes them; the same
    /// products in the same order, so the same bits. For head sizes that are a multiple of 8 (rows of whole 16 bytes) up to
    /// <see cref="AttentionDeepMaxDim"/>.
    /// </summary>
    internal const string AttentionDecodeDeepName = "attention_decode_h_deep";

    /// <summary>The largest head size attention_decode_h_deep takes: one dimension a thread of the block.</summary>
    internal const int AttentionDeepMaxDim = RowThreads;

    private static string AttentionText(FormattableString text) => text.ToString(CultureInfo.InvariantCulture);

    // The reciprocal LLVM's unsigned division by a scalar count (at least 1) takes, made once, in a scalar register.
    private static string AttentionReciprocal(RowWriter w, string count)
    {
        string f = w.V(), u = w.V(), negated = w.S(), r = w.S();
        w.L($"""
            v_cvt_f32_u32_e32 {f}, {count}
            s_sub_i32 {negated}, 0, {count}
            v_rcp_iflag_f32_e32 {f}, {f}
            v_mul_f32_e32 {f}, 0x4f7ffffe, {f}
            v_cvt_u32_f32_e32 {u}, {f}
            v_readfirstlane_b32 {r}, {u}
            s_mul_i32 {negated}, {negated}, {r}
            s_mul_hi_u32 {negated}, {r}, {negated}
            s_add_i32 {r}, {r}, {negated}
            """);
        return r;
    }

    // num / count and num mod count (scalars, unsigned) through the count's reciprocal: a high product, two corrections.
    private static (string Quotient, string Remainder) AttentionDivMod(RowWriter w, string num, string count, string reciprocal)
    {
        string q = w.S(), m = w.S(), t = w.S(), next = w.S();
        w.L($"""
            s_mul_hi_u32 {q}, {num}, {reciprocal}
            s_mul_i32 {t}, {q}, {count}
            s_sub_i32 {m}, {num}, {t}
            s_add_u32 {next}, {q}, 1
            s_sub_i32 {t}, {m}, {count}
            s_cmp_ge_u32 {m}, {count}
            s_cselect_b32 {m}, {t}, {m}
            s_cselect_b32 {q}, {next}, {q}
            s_add_u32 {next}, {q}, 1
            s_sub_i32 {t}, {m}, {count}
            s_cmp_ge_u32 {m}, {count}
            s_cselect_b32 {m}, {t}, {m}
            s_cselect_b32 {q}, {next}, {q}
            """);
        return (q, m);
    }

    /// <summary>
    /// The rows of the key/value cache an attention kernel reads (AttentionRows' and AttentionTiled's): float32 values; float16 or
    /// bfloat16 values two to a word (dimension d in word d / 2, its half d mod 2: the float16 cache, GcnKernels.Half.cs,
    /// and rows of bfloat16, KeyValueLayouts' stored rows); a row's float32 scale, then its int8 codes four to a word
    /// (dimension d in byte 4 + d), a key's score its scale times the dot of its codes, a value's weight times its scale;
    /// or (Codes8Groups, the int8 layout's rows) a float32 scale a group of the row's values, then the codes (the groups
    /// the row's words less dim / 4, each a power of two G of the values: CodeGroups; dimension d's scale word d / G, its
    /// code byte 4 · groups + d), a key's score the sum of each group's scale times the dot of its codes, a value its code
    /// times its group's scale.
    /// </summary>
    internal enum AttentionCache
    {
        Float32,
        Half16,
        Brain16,
        Codes8,
        Codes8Groups,
    }

    // `target` = the 16-bit value in the low (or, with `high`, the high) half of the cache word `word`, widened (exact):
    // float16 by v_cvt_f32_f16, bfloat16 as the high half of a float32.
    private static void AttentionWiden(RowWriter w, AttentionCache cache, string target, string word, bool high)
    {
        if (cache == AttentionCache.Brain16)
        {
            if (high)
            {
                w.L($"v_and_b32_e32 {target}, 0xffff0000, {word}");
            }
            else
            {
                w.L($"v_lshlrev_b32_e32 {target}, 16, {word}");
            }

            return;
        }

        if (high)
        {
            w.L($"v_lshrrev_b32_e32 {target}, 16, {word}");
            w.L($"v_cvt_f32_f16_e32 {target}, {target}");
            return;
        }

        w.L($"v_cvt_f32_f16_e32 {target}, {word}");
    }

    // `value`, a cache word, made the value its part at `shift` holds, widened in place (exact): a 16-bit value's half at
    // shift 0 or 16, an int8 code's byte at shift 0, 8, 16 or 24.
    private static void AttentionWidenPart(RowWriter w, AttentionCache cache, string value, string shift) => w.L($"{AttentionWidenPartText(cache, value, shift)}");

    private static string AttentionWidenPartText(AttentionCache cache, string value, string shift) => cache switch
    {
        AttentionCache.Brain16 => AttentionText($"""
            v_lshrrev_b32_e32 {value}, {shift}, {value}
            v_lshlrev_b32_e32 {value}, 16, {value}
            """),
        AttentionCache.Codes8 or AttentionCache.Codes8Groups => AttentionText($"""
            v_bfe_i32 {value}, {value}, {shift}, 8
            v_cvt_f32_i32_e32 {value}, {value}
            """),
        _ => AttentionText($"""
            v_lshrrev_b32_e32 {value}, {shift}, {value}
            v_cvt_f32_f16_e32 {value}, {value}
            """),
    };

    // a · b + c · d (+ e · f) in floats, 32-bit (an index below 2^31), in a fresh scalar register.
    private static string AttentionIndex(RowWriter w, params (string A, string B)[] terms)
    {
        string sum = w.S(), t = w.S();
        w.L($"s_mul_i32 {sum}, {terms[0].A}, {terms[0].B}");
        for (int i = 1; i < terms.Length; i++)
        {
            w.L($"s_mul_i32 {t}, {terms[i].A}, {terms[i].B}");
            w.L($"s_add_u32 {sum}, {sum}, {t}");
        }

        return sum;
    }

    // Attention of one query row a block over its range of keys (see the file's remarks).
    // With `rows` (attention_rows_*, GcnKernels.Decoding.cs), each row of a cache also starts no earlier than its
    // sequence's start, starts[(head / hpr) · steps + step] (Backend.AttentionRows); a row whose range is empty gets zeros.
    // With a `cache` of stored rows (AttentionCache: attention_decode_h and the spans attention_spans_h, _sb, _s8 and _s8g,
    // GcnKernels.Half.cs and HipBackend.Stored.cs): the keys and values are words of that form, each value widened in a
    // register; the cache rows of decoding (float16 only) are dim / 2 words, the spans' krow, khead and kbatch count
    // words. The spans then also take a range causal from the device position where flags bit 0 is clear (row i's last
    // slot min(pos + i mod steps, keyrows - 1), its first that one's window back; with bit 0 the tables), and with flags
    // bit 1 a position bias: bias[(row mod biasrows) · biascols + slot] added to the soft-capped scaled score of each slot
    // below biascols.
    // With `deep` (attention_decode_h_deep, a float16 cache's decoding only): a key's dot product takes its dimensions 32 a
    // batch, the batch's four 16-byte loads issued before its first product (a head a multiple of 8: rows of whole 16
    // bytes), and each slot's values 16 keys a batch, the batch's loads before its first product; the rest of a key (under
    // 32 dimensions) and of a tile (under 16 keys) as without. The products, their operands and order are the same, so a
    // wave waits for memory about once a batch, not once every 4 dimensions and every 4 keys: the same bits. It takes heads
    // up to 256 (one slot of dimensions a thread), and its batches share one set of registers: a register written lane by
    // lane in the tile loop stays live through it (the allocator keeps its other lanes), so each fresh one would add to the
    // kernel's peak.
    private static GcnKernelSource AttentionRows(string name, bool spans, bool rows = false, AttentionCache cache = AttentionCache.Float32, bool deep = false)
    {
        bool half = cache != AttentionCache.Float32, pairs = cache is AttentionCache.Half16 or AttentionCache.Brain16;
        bool codes = cache is AttentionCache.Codes8 or AttentionCache.Codes8Groups, grouped = cache == AttentionCache.Codes8Groups;
        if (!spans && cache is AttentionCache.Brain16 or AttentionCache.Codes8 or AttentionCache.Codes8Groups)
        {
            throw new ArgumentException($"{name}: the decoding kernel reads float32 and float16 caches; rows of {cache} are the spans'.", nameof(cache));
        }

        if (deep && (spans || rows || cache != AttentionCache.Half16))
        {
            throw new ArgumentException($"{name}: deep loads are the float16 cache's decoding kernel's alone.", nameof(deep));
        }

        var w = new RowWriter(name, arrays: 1, workgroupY: true, extraLds: 4 * AttentionTile + 4 * AttentionMaxDim);
        int weightsLds = w.ExtraLdsBase, queryLds = w.ExtraLdsBase + 4 * AttentionTile;
        var a = spans
            ? w.Arguments(half ? ["q", "keys", "values", "starts", "ends", "pos", "bias", "y", "lse", "part", "counters"] : ["q", "keys", "values", "starts", "ends", "y", "lse", "part", "counters"],
                [.. (string[])["heads", "group", "hpt", "rows", "keyrows", "dim", "scale", "softcap", "chunk", "splits", "qbatch", "qhead", "qrow", "kbatch", "khead", "krow",
                    "ybatch", "yhead", "yrow"], .. (half ? (string[])["steps", "window", "flags", "biasrows", "biascols", "n"] : ["n"])])
            : w.Arguments(rows ? ["q", "keys", "values", "pos", "y", "lse", "part", "counters", "starts"] : ["q", "keys", "values", "pos", "y", "lse", "part", "counters"],
                [.. (string[])["rph", "steps", "cap", "dim", "scale", "window", "softcap", "chunk", "splits"], .. (rows ? (string[])["hpr", "n"] : ["n"])]);
        string dim = a.Scalar("dim"), scale = a.Scalar("scale"), softcap = a.Scalar("softcap"), chunk = a.Scalar("chunk"), splits = a.Scalar("splits");
        string q = a.Pointer("q"), keys = a.Pointer("keys"), values = a.Pointer("values"), y = a.Pointer("y"), lse = a.Pointer("lse"), part = a.Pointer("part");

        // Once a call (rule 85): this block's split, a cached row's bytes, the slots of the dimensions a thread holds.
        string splitFirst = w.S(), splitEnd = w.S(), rowBytes = w.S(), dimPlus2 = w.S(), ln2 = w.S(), capInverse = w.V();
        w.L($"""
            s_mul_i32 {splitFirst}, s5, {chunk}
            s_add_u32 {splitEnd}, {splitFirst}, {chunk}
            s_lshl_b32 {rowBytes}, {(spans ? a.Scalar("krow") : dim)}, {(half && !spans ? 1 : 2)}
            s_add_u32 {dimPlus2}, {dim}, 2
            s_mov_b32 {ln2}, {RowWriter.Ln2}
            v_rcp_f32_e32 {capInverse}, {softcap}
            """);

        // Rows of a scale a group (once a call): the groups, log2 of a group's values, the codes' first byte, a group's
        // last dimension's mask.
        var (_, groupShift, codesAt) = grouped ? CodeGroups(w, dim, a.Scalar("krow")) : default;
        string groupMask = grouped ? w.S() : "";
        if (grouped)
        {
            w.L($"s_lshl_b32 {groupMask}, 1, {groupShift}");
            w.L($"s_sub_u32 {groupMask}, {groupMask}, 1");
        }

        int slots = deep ? 1 : AttentionSlots;                                 // the deep form: heads up to 256
        var dims = new string[AttentionSlots];
        var dimBytes = new string[AttentionSlots];
        var queryAt = new string[AttentionSlots];
        var valueAt = new string[AttentionSlots];
        var halfShift = new string[AttentionSlots];
        var scaleFrom = new string[AttentionSlots];
        for (int k = 0; k < slots; k++)
        {
            (dims[k], dimBytes[k], queryAt[k]) = (w.V(), w.V(), w.V());
            w.L($"v_add_u32_e32 {dims[k]}, 0x{RowThreads * k:x}, {w.Tid}");
            w.L($"v_lshlrev_b32_e32 {dimBytes[k]}, 2, {dims[k]}");
            w.L($"v_add_u32_e32 {queryAt[k]}, 0x{queryLds:x}, {dimBytes[k]}");
            if (!half)
            {
                valueAt[k] = dimBytes[k];
                continue;
            }

            // Stored rows: dimension d's word (its byte offset in a row) and the shift that brings its part low: a 16-bit
            // value's half d mod 2 of word d / 2, an int8 code's byte d mod 4 of word 1 + d / 4 (after the row's scale; by
            // groups, of word groups + d / 4, its group's scale at word d / G: `scaleFrom` that byte less the code's).
            (valueAt[k], halfShift[k]) = (w.V(), w.V());
            if (pairs)
            {
                w.L($"""
                    v_lshrrev_b32_e32 {valueAt[k]}, 1, {dims[k]}
                    v_lshlrev_b32_e32 {valueAt[k]}, 2, {valueAt[k]}
                    v_and_b32_e32 {halfShift[k]}, 1, {dims[k]}
                    v_lshlrev_b32_e32 {halfShift[k]}, 4, {halfShift[k]}
                    """);
            }
            else
            {
                w.L($"""
                    v_and_b32_e32 {valueAt[k]}, -4, {dims[k]}
                    v_add_u32_e32 {valueAt[k]}, {(grouped ? codesAt : "4")}, {valueAt[k]}
                    v_and_b32_e32 {halfShift[k]}, 3, {dims[k]}
                    v_lshlrev_b32_e32 {halfShift[k]}, 3, {halfShift[k]}
                    """);
                if (grouped)
                {
                    scaleFrom[k] = w.V();
                    w.L($"""
                        v_lshrrev_b32_e32 {scaleFrom[k]}, {groupShift}, {dims[k]}
                        v_lshlrev_b32_e32 {scaleFrom[k]}, 2, {scaleFrom[k]}
                        v_sub_u32_e32 {scaleFrom[k]}, {scaleFrom[k]}, {valueAt[k]}
                        """);
                }
            }
        }

        string tid4 = w.V(), weightAt = w.V();
        w.L($"v_lshlrev_b32_e32 {tid4}, 2, {w.Tid}");
        w.L($"v_add_u32_e32 {weightAt}, 0x{weightsLds:x}, {tid4}");

        // The rows' constants: for a cache, the device position and the reciprocals of rph and steps; for ranges, those of
        // rows, heads, group and hpt.
        string position = "", last = "", capRow = "", byRph = "", bySteps = "", byRows = "", byHeads = "", byGroup = "", byTables = "", byBiasRows = "";
        if (spans)
        {
            (byRows, byHeads, byGroup, byTables) = (AttentionReciprocal(w, a.Scalar("rows")), AttentionReciprocal(w, a.Scalar("heads")),
                AttentionReciprocal(w, a.Scalar("group")), AttentionReciprocal(w, a.Scalar("hpt")));
            if (half)
            {
                // The causal ranges' device position (read only without tables: pos is 0 with them) and the reciprocals of
                // steps and of the bias's rows.
                string bits = w.S(), value = w.V();
                position = w.S();
                w.L($"""
                    s_mov_b32 {position}, 0
                    s_bitcmp1_b32 {a.Scalar("flags")}, 0
                    s_cbranch_scc1 .La_no_position
                    s_load_dword {bits}, {a.Pointer("pos")}, 0x0
                    v_cvt_u32_f32_e32 {value}, {bits}
                    v_readfirstlane_b32 {position}, {value}
                    """);
                w.Label(".La_no_position");
                (bySteps, byBiasRows) = (AttentionReciprocal(w, a.Scalar("steps")), AttentionReciprocal(w, a.Scalar("biasrows")));
            }
        }
        else
        {
            string bits = w.S(), value = w.V();
            (position, last, capRow) = (w.S(), w.S(), w.S());
            w.L($"""
                s_load_dword {bits}, {a.Pointer("pos")}, 0x0
                v_cvt_u32_f32_e32 {value}, {bits}
                v_readfirstlane_b32 {position}, {value}
                s_sub_u32 {last}, {a.Scalar("cap")}, 1
                s_mul_i32 {capRow}, {a.Scalar("cap")}, {dim}
                """);
            if (half)
            {
                w.L($"s_lshr_b32 {capRow}, {capRow}, 1");                   // a head's rows of dim / 2 words (dim even)
            }

            (byRph, bySteps) = (AttentionReciprocal(w, a.Scalar("rph")), AttentionReciprocal(w, a.Scalar("steps")));
            byTables = rows ? AttentionReciprocal(w, a.Scalar("hpr")) : "";
        }

        w.BeginRows(a.Scalar("n"));

        // This row's range [begin, end) and the offsets (in floats) of its query row, its key/value head and its output (and
        // with a float16 cache's spans, of its row of the bias).
        string begin = w.S(), end = w.S(), queryOffset, cacheOffset, outputOffset, biasOffset = "";
        if (spans)
        {
            var (headAll, index) = AttentionDivMod(w, w.Row, a.Scalar("rows"), byRows);
            var (batch, head) = AttentionDivMod(w, headAll, a.Scalar("heads"), byHeads);
            var (kv, _) = AttentionDivMod(w, head, a.Scalar("group"), byGroup);
            var (table, _) = AttentionDivMod(w, headAll, a.Scalar("hpt"), byTables);
            string keyRows = a.Scalar("keyrows");
            if (half)
            {
                w.L($"s_bitcmp1_b32 {a.Scalar("flags")}, 0");
                w.L($"s_cbranch_scc0 .La_causal");
            }

            string at = AttentionIndex(w, (table, a.Scalar("rows")));
            w.L($"s_add_u32 {at}, {at}, {index}");
            string startAt = w.ElementAddress(a.Pointer("starts"), at), endAt = w.ElementAddress(a.Pointer("ends"), at);
            string first = w.V(), past = w.V();
            w.L($"""
                global_load_dword {first}, {w.Zero}, {startAt}
                global_load_dword {past}, {w.Zero}, {endAt}
                v_cvt_i32_f32_e32 {first}, {first}
                v_cvt_i32_f32_e32 {past}, {past}
                v_readfirstlane_b32 {begin}, {first}
                v_readfirstlane_b32 {end}, {past}
                s_max_i32 {begin}, {begin}, 0
                s_min_i32 {begin}, {begin}, {keyRows}
                s_max_i32 {end}, {end}, 0
                s_min_i32 {end}, {end}, {keyRows}
                """);
            if (half)
            {
                // Causal from the position: row i's last slot min(pos + i mod steps, keyrows - 1), from that one's window back.
                w.L($"s_branch .La_ranged");
                w.Label(".La_causal");
                var (_, step) = AttentionDivMod(w, index, a.Scalar("steps"), bySteps);
                string window = a.Scalar("window"), t = w.S(), limit = w.S();
                w.L($"""
                    s_sub_u32 {limit}, {keyRows}, 1
                    s_add_u32 {end}, {position}, {step}
                    s_min_u32 {end}, {end}, {limit}
                    s_add_u32 {end}, {end}, 1
                    s_sub_u32 {t}, {end}, {window}
                    s_cmp_gt_u32 {end}, {window}
                    s_cselect_b32 {begin}, {t}, 0
                    s_cmp_eq_u32 {window}, 0
                    s_cselect_b32 {begin}, 0, {begin}
                    """);
                w.Label(".La_ranged");
                var (_, biasRow) = AttentionDivMod(w, w.Row, a.Scalar("biasrows"), byBiasRows);
                biasOffset = AttentionIndex(w, (biasRow, a.Scalar("biascols")));
            }

            queryOffset = AttentionIndex(w, (batch, a.Scalar("qbatch")), (head, a.Scalar("qhead")), (index, a.Scalar("qrow")));
            cacheOffset = AttentionIndex(w, (batch, a.Scalar("kbatch")), (kv, a.Scalar("khead")));
            outputOffset = AttentionIndex(w, (batch, a.Scalar("ybatch")), (head, a.Scalar("yhead")), (index, a.Scalar("yrow")));
        }
        else
        {
            var (head, index) = AttentionDivMod(w, w.Row, a.Scalar("rph"), byRph);
            var (_, step) = AttentionDivMod(w, index, a.Scalar("steps"), bySteps);
            string window = a.Scalar("window"), t = w.S();
            w.L($"""
                s_add_u32 {end}, {position}, {step}
                s_min_u32 {end}, {end}, {last}
                s_add_u32 {end}, {end}, 1
                s_sub_u32 {t}, {end}, {window}
                s_cmp_gt_u32 {end}, {window}
                s_cselect_b32 {begin}, {t}, 0
                s_cmp_eq_u32 {window}, 0
                s_cselect_b32 {begin}, 0, {begin}
                """);
            if (rows)
            {
                // The row's sequence starts at starts[(head / hpr) · steps + step] (a float; negative counts as 0).
                var (table, _) = AttentionDivMod(w, head, a.Scalar("hpr"), byTables);
                string at = AttentionIndex(w, (table, a.Scalar("steps")));
                w.L($"s_add_u32 {at}, {at}, {step}");
                string startAt = w.ElementAddress(a.Pointer("starts"), at), first = w.V(), start = w.S();
                w.L($"""
                    global_load_dword {first}, {w.Zero}, {startAt}
                    v_cvt_i32_f32_e32 {first}, {first}
                    v_readfirstlane_b32 {start}, {first}
                    s_max_i32 {start}, {start}, 0
                    s_max_u32 {begin}, {begin}, {start}
                    """);
            }

            queryOffset = AttentionIndex(w, (w.Row, dim));
            outputOffset = queryOffset;
            cacheOffset = AttentionIndex(w, (head, capRow));
        }

        string lo = w.S(), hi = w.S();
        w.L($"s_max_u32 {lo}, {begin}, {splitFirst}");
        w.L($"s_min_u32 {hi}, {end}, {splitEnd}");
        string qb = w.ElementAddress(q, queryOffset), kb = w.ElementAddress(keys, cacheOffset), vb = w.ElementAddress(values, cacheOffset);
        string yb = w.ElementAddress(y, outputOffset);

        // The query row into LDS.
        for (int k = 0; k < slots; k++)
        {
            string saved = w.SPair(), value = w.V();
            if (k > 0)
            {
                w.L($"s_cmp_le_u32 {dim}, 0x{RowThreads * k:x}");
                w.L($"s_cbranch_scc1 .La_query{k}");
            }

            w.L($"""
                v_cmp_gt_u32_e32 vcc, {dim}, {dims[k]}
                s_and_saveexec_b64 {saved}, vcc
                global_load_dword {value}, {dimBytes[k]}, {qb}
                ds_write_b32 {queryAt[k]}, {value}
                s_or_b64 exec, exec, {saved}
                """);
            if (k > 0)
            {
                w.Label($".La_query{k}");
            }
        }

        w.L($"s_barrier");
        string max = w.V(), sum = w.V(), c0 = w.S();
        var acc = new string[AttentionSlots];
        w.L($"v_mov_b32_e32 {max}, {RowWriter.NegativeInfinity}");
        w.L($"v_mov_b32_e32 {sum}, 0");
        for (int k = 0; k < slots; k++)
        {
            acc[k] = w.V();
            w.L($"v_mov_b32_e32 {acc[k]}, 0");
        }

        w.L($"s_mov_b32 {c0}, {lo}");

        // Deep: the registers every batch shares (16 words or values in flight, a batch of 4 from the LDS, 4 widened values).
        int[] pool = deep ? [AttentionFirst(AttentionRange(w, 4)), AttentionFirst(AttentionRange(w, 4)), AttentionFirst(AttentionRange(w, 4)), AttentionFirst(AttentionRange(w, 4))] : [];
        string batchRange = deep ? AttentionText($"%v[{AttentionRange(w, 4)}]") : "";
        int batchFirst = deep ? AttentionFirst(batchRange) : 0;
        string[] widened = deep ? [w.V(), w.V(), w.V(), w.V()] : [];
        string Pooled(int i) => AttentionText($"%v{pool[i / 4] + i % 4}");
        w.Label(".La_tile");
        string count = w.S(), inTile = w.SPair(), score = w.V();
        w.L($"""
            s_cmp_ge_u32 {c0}, {hi}
            s_cbranch_scc1 .La_tiles_end
            s_sub_u32 {count}, {hi}, {c0}
            s_min_u32 {count}, {count}, 0x{AttentionTile:x}
            v_mov_b32_e32 {score}, {RowWriter.NegativeInfinity}
            v_cmp_gt_u32_e32 vcc, {count}, {w.Tid}
            s_and_saveexec_b64 {inTile}, vcc
            """);

        // Phase 1: this thread's key c0 + tid, its dot product with the query in dimension order, four a step.
        string key = w.V(), at4 = w.V(), dot = w.V(), queryRead = w.V(), d = w.S(), dim4 = w.S(), keyScale = w.V(), rowAt = grouped ? w.V() : "", groupTotal = grouped ? w.V() : "";
        w.L($"""
            v_add_u32_e32 {key}, {c0}, {w.Tid}
            v_mul_lo_u32 {at4}, {key}, {rowBytes}
            v_mov_b32_e32 {dot}, 0
            v_mov_b32_e32 {queryRead}, 0x{queryLds:x}
            s_mov_b32 {d}, 0
            s_and_b32 {dim4}, {dim}, -4
            """);
        if (grouped)
        {
            // An int8 row of a scale a group: its scales, then its codes; each group's dot product is added times its scale.
            w.L($"v_mov_b32_e32 {rowAt}, {at4}");
            w.L($"v_add_u32_e32 {at4}, {codesAt}, {at4}");
            w.L($"v_mov_b32_e32 {groupTotal}, 0");
        }
        else if (codes)
        {
            // An int8 row: its float32 scale, then its codes from the next word.
            w.L($"global_load_dword {keyScale}, {at4}, {kb}");
            w.L($"v_add_u32_e32 {at4}, 4, {at4}");
        }

        if (deep)
        {
            // Deep: 32 dimensions (16 words) a batch, its four 16-byte loads issued first, then each 4 dimensions' products
            // as below, in order; the rest of the key (under 32) by the loop below.
            string dim32 = w.S();
            w.L($"s_and_b32 {dim32}, {dim}, -32");
            w.Label(".La_dot32");
            w.L($"s_cmp_ge_u32 {d}, {dim32}");
            w.L($"s_cbranch_scc1 .La_dot32_end");
            for (int i = 0; i < 4; i++)
            {
                w.L($"global_load_dwordx4 %v[{pool[i]}:{pool[i] + 3}], {at4}, {kb}{AttentionOffset(16 * i)}");
            }

            for (int g = 0; g < 8; g++)
            {
                for (int e = 0; e < 4; e++)
                {
                    AttentionWiden(w, cache, widened[e], Pooled(2 * g + e / 2), e % 2 == 1);
                }

                w.L($"ds_read_b128 {batchRange}, {queryRead}{AttentionOffset(16 * g)}");
                for (int e = 0; e < 4; e++)
                {
                    w.L($"v_fma_f32 {dot}, %v{batchFirst + e}, {widened[e]}, {dot}");
                }
            }

            w.L($"""
                v_add_u32_e32 {at4}, 64, {at4}
                v_add_u32_e32 {queryRead}, 0x80, {queryRead}
                s_add_u32 {d}, {d}, 32
                s_branch .La_dot32
                """);
            w.Label(".La_dot32_end");
        }

        w.Label(".La_dot");
        w.L($"s_cmp_ge_u32 {d}, {dim4}");
        w.L($"s_cbranch_scc1 .La_dot_end");
        string queries = deep ? batchRange : AttentionText($"%v[{AttentionRange(w, 4)}]");
        int qFirst = AttentionFirst(queries);
        var xs = new string[4];
        if (pairs)
        {
            // Two words (four 16-bit values) a step, each widened in a register: the same four products in order.
            string w0 = deep ? Pooled(0) : w.V(), w1 = deep ? Pooled(1) : w.V();
            w.L($"global_load_dword {w0}, {at4}, {kb}");
            w.L($"global_load_dword {w1}, {at4}, {kb} offset:4");
            for (int e = 0; e < 4; e++)
            {
                xs[e] = deep ? widened[e] : w.V();
                AttentionWiden(w, cache, xs[e], e < 2 ? w0 : w1, e % 2 == 1);
            }
        }
        else if (codes)
        {
            // One word (four int8 codes) a step, each code widened in a register.
            string word = w.V();
            w.L($"global_load_dword {word}, {at4}, {kb}");
            for (int e = 0; e < 4; e++)
            {
                xs[e] = w.V();
                w.L($"v_bfe_i32 {xs[e]}, {word}, {8 * e}, 8");
                w.L($"v_cvt_f32_i32_e32 {xs[e]}, {xs[e]}");
            }
        }
        else
        {
            for (int e = 0; e < 4; e++)
            {
                xs[e] = w.V();
                w.L($"global_load_dword {xs[e]}, {at4}, {kb}{AttentionOffset(4 * e)}");
            }
        }

        w.L($"ds_read_b128 {queries}, {queryRead}");
        for (int e = 0; e < 4; e++)
        {
            w.L($"v_fma_f32 {dot}, %v{qFirst + e}, {xs[e]}, {dot}");
        }

        if (grouped)
        {
            // A group's last four dimensions: its dot product times its scale (word d / G of the row) into the total.
            GroupDotEnd(w, d, groupShift, groupMask, rowAt, kb, [(dot, groupTotal)], ".La_dot_group");
        }

        w.L($"""
            v_add_u32_e32 {at4}, {(codes ? 4 : pairs ? 8 : 16)}, {at4}
            v_add_u32_e32 {queryRead}, 16, {queryRead}
            s_add_u32 {d}, {d}, 4
            s_branch .La_dot
            """);
        w.Label(".La_dot_end");
        string rest = w.S();
        w.L($"s_and_b32 {rest}, {dim}, 3");
        if (pairs)
        {
            // An even head: two dimensions (one word) or none left.
            string word = deep ? Pooled(0) : w.V(), x0 = deep ? widened[0] : w.V(), x1 = deep ? widened[1] : w.V(), q0 = deep ? widened[2] : w.V(),
                q1 = deep ? widened[3] : w.V();
            w.L($"""
                s_cmp_eq_u32 {rest}, 0
                s_cbranch_scc1 .La_dot_tail
                global_load_dword {word}, {at4}, {kb}
                ds_read_b32 {q0}, {queryRead}
                ds_read_b32 {q1}, {queryRead} offset:4
                """);
            AttentionWiden(w, cache, x0, word, high: false);
            AttentionWiden(w, cache, x1, word, high: true);
            w.L($"v_fma_f32 {dot}, {q0}, {x0}, {dot}");
            w.L($"v_fma_f32 {dot}, {q1}, {x1}, {dot}");
        }
        else if (!codes)                                                       // int8 rows: a multiple of 4, none left
        {
            for (int e = 0; e < 3; e++)
            {
                string x = w.V(), qe = w.V();
                w.L($"s_cmp_le_u32 {rest}, {e}");
                w.L($"s_cbranch_scc1 .La_dot_tail");
                w.L($"global_load_dword {x}, {at4}, {kb}{AttentionOffset(4 * e)}");

                w.L($"ds_read_b32 {qe}, {queryRead}{AttentionOffset(4 * e)}");
                w.L($"v_fma_f32 {dot}, {qe}, {x}, {dot}");
            }
        }

        w.Label(".La_dot_tail");
        if (grouped)
        {
            w.L($"v_mov_b32_e32 {dot}, {groupTotal}");                            // the key's score: its groups' scaled dot products
        }
        else if (codes)
        {
            w.L($"v_mul_f32_e32 {dot}, {dot}, {keyScale}");                 // the key's score: its scale times the dot of its codes
        }

        string capped = w.V();
        w.L($"""
            v_mul_f32_e32 {score}, {scale}, {dot}
            s_cmp_gt_i32 {softcap}, 0
            s_cbranch_scc0 .La_capped
            v_mul_f32_e32 {capped}, {score}, {capInverse}
            v_mul_f32_e32 {capped}, 0x4038aa3b, {capped}
            v_exp_f32_e32 {capped}, {capped}
            v_add_f32_e32 {capped}, 1.0, {capped}
            v_rcp_f32_e32 {capped}, {capped}
            v_fma_f32 {capped}, {capped}, -2.0, 1.0
            v_mul_f32_e32 {score}, {softcap}, {capped}
            """);
        w.Label(".La_capped");
        if (spans && half)
        {
            // The position bias (flags bit 1): bias[(row mod biasrows) · biascols + key] for a key below biascols.
            string biasAt = w.V(), biasValue = w.V(), inBias = w.SPair();
            string biasBase = w.ElementAddress(a.Pointer("bias"), biasOffset);
            w.L($"""
                s_bitcmp1_b32 {a.Scalar("flags")}, 1
                s_cbranch_scc0 .La_biased
                v_cmp_gt_u32_e32 vcc, {a.Scalar("biascols")}, {key}
                s_and_saveexec_b64 {inBias}, vcc
                v_lshlrev_b32_e32 {biasAt}, 2, {key}
                global_load_dword {biasValue}, {biasAt}, {biasBase}
                v_add_f32_e32 {score}, {score}, {biasValue}
                s_or_b64 exec, exec, {inBias}
                """);
            w.Label(".La_biased");
        }

        w.L($"s_or_b64 exec, exec, {inTile}");

        // Phase 2: the tile's maximum, the rescale of what came before, the weights (to LDS) and their sum.
        string best = w.V(), top = w.V(), shift = w.V(), alpha = w.V(), p = w.V(), total = w.V(), tileAt = w.S();
        w.L($"v_mov_b32_e32 {best}, {score}");
        w.Reduce(RowWriter.Max, best);
        w.L($"""
            v_max_f32_e32 {top}, {max}, {best}
            v_cmp_eq_f32_e32 vcc, {RowWriter.NegativeInfinity}, {top}
            v_cndmask_b32_e64 {shift}, {top}, 0, vcc
            v_sub_f32_e32 {alpha}, {max}, {shift}
            v_mul_f32_e32 {alpha}, {RowWriter.Log2E}, {alpha}
            v_exp_f32_e32 {alpha}, {alpha}
            {RowWriter.Exp(p, score, shift)}
            """);
        if (codes && !grouped)
        {
            // An int8 row's value weighs its weight times its scale (staged so; the sum below stays the weights').
            // (By groups, the weight is staged alone and each value is its code times its group's scale.)
            string weighted = w.V(), valueScale = w.V(), scaleAt = w.V(), within = w.SPair();
            w.L($"""
                v_mov_b32_e32 {weighted}, 0
                v_cmp_gt_u32_e32 vcc, {count}, {w.Tid}
                s_and_saveexec_b64 {within}, vcc
                v_mul_lo_u32 {scaleAt}, {key}, {rowBytes}
                global_load_dword {valueScale}, {scaleAt}, {vb}
                v_mul_f32_e32 {weighted}, {p}, {valueScale}
                s_or_b64 exec, exec, {within}
                ds_write_b32 {weightAt}, {weighted}
                """);
        }
        else
        {
            w.L($"ds_write_b32 {weightAt}, {p}");
        }

        w.L($"v_mov_b32_e32 {total}, {p}");
        w.Reduce(RowWriter.Add, total);
        w.L($"""
            v_fma_f32 {sum}, {sum}, {alpha}, {total}
            v_mov_b32_e32 {max}, {top}
            s_mul_i32 {tileAt}, {c0}, {rowBytes}
            """);

        // Phase 3: each thread's dimensions rescaled, then the tile's weighted values added in key order, four a step.
        for (int k = 0; k < slots; k++)
        {
            string saved = w.SPair(), o = w.V(), weightRead = w.V(), j = w.S(), count4 = w.S();
            if (k > 0)
            {
                w.L($"s_cmp_le_u32 {dim}, 0x{RowThreads * k:x}");
                w.L($"s_cbranch_scc1 .La_slot{k}");
            }

            w.L($"""
                v_cmp_gt_u32_e32 vcc, {dim}, {dims[k]}
                s_and_saveexec_b64 {saved}, vcc
                v_mul_f32_e32 {acc[k]}, {acc[k]}, {alpha}
                v_add_u32_e32 {o}, {tileAt}, {valueAt[k]}
                v_mov_b32_e32 {weightRead}, 0x{weightsLds:x}
                s_mov_b32 {j}, 0
                s_and_b32 {count4}, {count}, -4
                """);
            if (deep)
            {
                // Deep: 16 keys a batch, its loads issued first (each key's word a row on), then its products in key order;
                // the rest of the tile (under 16 keys) by the loops below.
                string count16 = w.S();
                w.L($"s_and_b32 {count16}, {count}, -16");
                w.Label($".La_acc{k}_16");
                w.L($"s_cmp_ge_u32 {j}, {count16}");
                w.L($"s_cbranch_scc1 .La_acc{k}_16_end");
                for (int e = 0; e < 16; e++)
                {
                    w.L($"global_load_dword {Pooled(e)}, {o}, {vb}");
                    w.L($"v_add_u32_e32 {o}, {rowBytes}, {o}");
                }

                for (int e = 0; e < 16; e++)
                {
                    AttentionWidenPart(w, cache, Pooled(e), halfShift[k]);
                }

                for (int g = 0; g < 4; g++)
                {
                    w.L($"ds_read_b128 {batchRange}, {weightRead}{AttentionOffset(16 * g)}");
                    for (int e = 0; e < 4; e++)
                    {
                        w.L($"v_fma_f32 {acc[k]}, %v{batchFirst + e}, {Pooled(4 * g + e)}, {acc[k]}");
                    }
                }

                w.L($"""
                    v_add_u32_e32 {weightRead}, 64, {weightRead}
                    s_add_u32 {j}, {j}, 16
                    s_branch .La_acc{k}_16
                    """);
                w.Label($".La_acc{k}_16_end");
            }

            w.Label($".La_acc{k}");
            w.L($"s_cmp_ge_u32 {j}, {count4}");
            w.L($"s_cbranch_scc1 .La_acc{k}_tail");
            var at = new string[4];
            var vs = new string[4];
            at[0] = o;
            for (int e = 1; e < 4; e++)
            {
                at[e] = deep ? widened[e - 1] : w.V();
                w.L($"v_add_u32_e32 {at[e]}, {rowBytes}, {at[e - 1]}");
            }

            for (int e = 0; e < 4; e++)
            {
                vs[e] = deep ? Pooled(e) : w.V();
                w.L($"global_load_dword {vs[e]}, {at[e]}, {vb}");
            }

            var groupScales = new string[4];
            for (int e = 0; grouped && e < 4; e++)
            {
                (groupScales[e], string scaleAt) = (w.V(), w.V());
                w.L($"v_add_u32_e32 {scaleAt}, {scaleFrom[k]}, {at[e]}");
                w.L($"global_load_dword {groupScales[e]}, {scaleAt}, {vb}");
            }

            for (int e = 0; half && e < 4; e++)
            {
                AttentionWidenPart(w, cache, vs[e], halfShift[k]);
                if (grouped)
                {
                    w.L($"v_mul_f32_e32 {vs[e]}, {vs[e]}, {groupScales[e]}");   // the code times its group's scale
                }
            }

            string weights = deep ? batchRange : AttentionText($"%v[{AttentionRange(w, 4)}]");
            int wFirst = AttentionFirst(weights);
            w.L($"ds_read_b128 {weights}, {weightRead}");
            for (int e = 0; e < 4; e++)
            {
                w.L($"v_fma_f32 {acc[k]}, %v{wFirst + e}, {vs[e]}, {acc[k]}");
            }

            w.L($"""
                v_add_u32_e32 {o}, {rowBytes}, {at[3]}
                v_add_u32_e32 {weightRead}, 16, {weightRead}
                s_add_u32 {j}, {j}, 4
                s_branch .La_acc{k}
                """);
            w.Label($".La_acc{k}_tail");
            string v1 = deep ? Pooled(4) : w.V(), w1 = deep ? widened[3] : w.V(), s1 = grouped ? w.V() : "", s1At = grouped ? w.V() : "";
            w.L($"""
                s_cmp_ge_u32 {j}, {count}
                s_cbranch_scc1 .La_acc{k}_end
                global_load_dword {v1}, {o}, {vb}
                ds_read_b32 {w1}, {weightRead}
                """);
            if (grouped)
            {
                w.L($"v_add_u32_e32 {s1At}, {scaleFrom[k]}, {o}");
                w.L($"global_load_dword {s1}, {s1At}, {vb}");
            }

            w.L($"""
                {(half ? AttentionWidenPartText(cache, v1, halfShift[k]) : "")}
                {(grouped ? AttentionText($"v_mul_f32_e32 {v1}, {v1}, {s1}") : "")}
                v_fma_f32 {acc[k]}, {w1}, {v1}, {acc[k]}
                v_add_u32_e32 {o}, {rowBytes}, {o}
                v_add_u32_e32 {weightRead}, 4, {weightRead}
                s_add_u32 {j}, {j}, 1
                s_branch .La_acc{k}_tail
                """);
            w.Label($".La_acc{k}_end");
            w.L($"s_or_b64 exec, exec, {saved}");
            if (k > 0)
            {
                w.Label($".La_slot{k}");
            }
        }

        w.L($"s_add_u32 {c0}, {c0}, 0x{AttentionTile:x}");
        w.L($"s_branch .La_tile");
        w.Label(".La_tiles_end");

        // The row's output (one split), or this split's part.
        string inverse = w.V();
        w.L($"""
            s_cmp_eq_u32 {splits}, 1
            s_cbranch_scc0 .La_part
            v_rcp_f32_e32 {inverse}, {sum}
            v_cmp_lt_f32_e32 vcc, 0, {sum}
            v_cndmask_b32_e32 {inverse}, 0, {inverse}, vcc
            """);
        for (int k = 0; k < slots; k++)
        {
            string saved = w.SPair(), o = w.V();
            if (k > 0)
            {
                w.L($"s_cmp_le_u32 {dim}, 0x{RowThreads * k:x}");
                w.L($"s_cbranch_scc1 .La_out{k}");
            }

            w.L($"""
                v_cmp_gt_u32_e32 vcc, {dim}, {dims[k]}
                s_and_saveexec_b64 {saved}, vcc
                v_mul_f32_e32 {o}, {acc[k]}, {inverse}
                global_store_dword {dimBytes[k]}, {o}, {yb}
                s_or_b64 exec, exec, {saved}
                """);
            if (k > 0)
            {
                w.Label($".La_out{k}");
            }
        }

        string logSumExp = w.V();
        w.L($"""
            s_cmp_eq_u64 {lse}, 0
            s_cbranch_scc1 .La_row_end
            v_log_f32_e32 {logSumExp}, {sum}
            v_fma_f32 {logSumExp}, {logSumExp}, {ln2}, {max}
            """);
        w.StoreFirstLane((w.ElementAddress(lse, w.Row), logSumExp));
        w.L($"s_branch .La_row_end");
        w.Label(".La_part");
        string partIndex = w.S();
        w.L($"""
            s_mul_i32 {partIndex}, {w.Row}, {splits}
            s_add_u32 {partIndex}, {partIndex}, s5
            s_mul_i32 {partIndex}, {partIndex}, {dimPlus2}
            """);
        string pb = w.ElementAddress(part, partIndex), first0 = w.SPair();
        w.L($"""
            v_cmp_eq_u32_e32 vcc, 0, {w.Tid}
            s_and_saveexec_b64 {first0}, vcc
            global_store_dword {w.Zero}, {max}, {pb}
            global_store_dword {w.Zero}, {sum}, {pb} offset:4
            s_or_b64 exec, exec, {first0}
            """);
        for (int k = 0; k < slots; k++)
        {
            string saved = w.SPair();
            if (k > 0)
            {
                w.L($"s_cmp_le_u32 {dim}, 0x{RowThreads * k:x}");
                w.L($"s_cbranch_scc1 .La_partout{k}");
            }

            w.L($"""
                v_cmp_gt_u32_e32 vcc, {dim}, {dims[k]}
                s_and_saveexec_b64 {saved}, vcc
                global_store_dword {dimBytes[k]}, {acc[k]}, {pb} offset:8
                s_or_b64 exec, exec, {saved}
                """);
            if (k > 0)
            {
                w.Label($".La_partout{k}");
            }
        }

        // With counters (not 0): the row's last split block merges its splits in split order (attention_merge_f32's
        // body); without, attention_merge_f32 does in a second launch.
        string counters = a.Pointer("counters"), rowPart = w.S(), partStride = w.S();
        w.L($"""
            s_cmp_eq_u64 {counters}, 0
            s_cbranch_scc1 .La_row_end
            """);
        BlockArrive(w, counters, w.Row, splits, ".La_row_end", weightsLds);
        w.L($"""
            s_mul_i32 {rowPart}, {w.Row}, {splits}
            s_mul_i32 {rowPart}, {rowPart}, {dimPlus2}
            s_lshl_b32 {partStride}, {dimPlus2}, 2
            """);
        AttentionMergeRow(w, ".La_m", w.ElementAddress(part, rowPart), partStride, splits, dim, yb, lse, ln2, glc: true);
        w.Label(".La_row_end");
        w.EndRows();
        return w.Source();
    }

    // A range of adjacent fresh vector registers ("first:last") from the writer, and its first register's number.
    private static string AttentionRange(RowWriter w, int count)
    {
        string first = w.V();
        for (int i = 1; i < count; i++)
        {
            w.V();
        }

        int id = AttentionFirst(first);
        return AttentionText($"{id}:{id + count - 1}");
    }

    private static int AttentionFirst(string register)
    {
        int at = 0;
        while (!char.IsAsciiDigit(register[at]))
        {
            at++;
        }

        int stop = at;
        while (stop < register.Length && char.IsAsciiDigit(register[stop]))
        {
            stop++;
        }

        return int.Parse(register.AsSpan(at, stop - at), CultureInfo.InvariantCulture);
    }

    private static string AttentionOffset(int bytes) => bytes == 0 ? "" : AttentionText($" offset:{bytes}");

    // The splits of rows (part[row, split] = max, sum, accumulators) merged in split order: M = the largest max, each
    // split's terms scaled by e^(max - M), y = Σ accumulators / Σ sums (zeros and a log-sum-exp of -∞ for an empty row).
    private static GcnKernelSource AttentionMerge()
    {
        var w = new RowWriter("attention_merge_f32", arrays: 0);
        var a = w.Arguments(["part", "y", "lse"], ["splits", "dim", "heads", "rows", "ybatch", "yhead", "yrow", "n"]);
        string part = a.Pointer("part"), y = a.Pointer("y"), lse = a.Pointer("lse");
        string splits = a.Scalar("splits"), dim = a.Scalar("dim");
        string dimPlus2 = w.S(), stride = w.S(), ln2 = w.S();
        w.L($"""
            s_add_u32 {dimPlus2}, {dim}, 2
            s_lshl_b32 {stride}, {dimPlus2}, 2
            s_mov_b32 {ln2}, {RowWriter.Ln2}
            """);
        string byRows = AttentionReciprocal(w, a.Scalar("rows")), byHeads = AttentionReciprocal(w, a.Scalar("heads"));
        w.BeginRows(a.Scalar("n"));
        string partIndex = AttentionIndex(w, (w.Row, splits));
        w.L($"s_mul_i32 {partIndex}, {partIndex}, {dimPlus2}");
        string pb = w.ElementAddress(part, partIndex);
        var (headAll, index) = AttentionDivMod(w, w.Row, a.Scalar("rows"), byRows);
        var (batch, head) = AttentionDivMod(w, headAll, a.Scalar("heads"), byHeads);
        string outputOffset = AttentionIndex(w, (batch, a.Scalar("ybatch")), (head, a.Scalar("yhead")), (index, a.Scalar("yrow")));
        string yb = w.ElementAddress(y, outputOffset);
        AttentionMergeRow(w, ".Lm", pb, stride, splits, dim, yb, lse, ln2, glc: false);
        w.EndRows();
        return w.Source();
    }

    // One row's merge of its splits' parts at pb (a split every `stride` bytes: max, sum, then the accumulators), into
    // its output at yb and, when lse is not 0, lse[row]: attention_merge_f32's body, and the last split block's in the
    // attention kernels (there with glc: other blocks stored the parts).
    private static void AttentionMergeRow(RowWriter w, string label, string pb, string stride, string splits, string dim, string yb, string lse, string ln2, bool glc)
    {
        string coherent = glc ? " scope:SCOPE_DEV" : "";
        string max = w.V(), offset = w.V(), m = w.V(), s = w.S();
        w.L($"""
            v_mov_b32_e32 {max}, {RowWriter.NegativeInfinity}
            v_mov_b32_e32 {offset}, 0
            s_mov_b32 {s}, 0
            """);
        w.Label($"{label}_max");
        w.L($"""
            s_cmp_ge_u32 {s}, {splits}
            s_cbranch_scc1 {label}_max_end
            global_load_dword {m}, {offset}, {pb}{coherent}
            v_max_f32_e32 {max}, {max}, {m}
            v_add_u32_e32 {offset}, {stride}, {offset}
            s_add_u32 {s}, {s}, 1
            s_branch {label}_max
            """);
        w.Label($"{label}_max_end");
        string shift = w.V(), sum = w.V(), l = w.V(), e = w.V();
        w.L($"""
            v_cmp_eq_f32_e32 vcc, {RowWriter.NegativeInfinity}, {max}
            v_cndmask_b32_e64 {shift}, {max}, 0, vcc
            v_mov_b32_e32 {sum}, 0
            v_mov_b32_e32 {offset}, 0
            s_mov_b32 {s}, 0
            """);
        w.Label($"{label}_sum");
        w.L($"""
            s_cmp_ge_u32 {s}, {splits}
            s_cbranch_scc1 {label}_sum_end
            global_load_dword {m}, {offset}, {pb}{coherent}
            global_load_dword {l}, {offset}, {pb} offset:4{coherent}
            {RowWriter.Exp(e, m, shift)}
            v_fma_f32 {sum}, {l}, {e}, {sum}
            v_add_u32_e32 {offset}, {stride}, {offset}
            s_add_u32 {s}, {s}, 1
            s_branch {label}_sum
            """);
        w.Label($"{label}_sum_end");
        string inverse = w.V();
        w.L($"""
            v_rcp_f32_e32 {inverse}, {sum}
            v_cmp_lt_f32_e32 vcc, 0, {sum}
            v_cndmask_b32_e32 {inverse}, 0, {inverse}, vcc
            """);
        string logSumExp = w.V();
        w.L($"""
            s_cmp_eq_u64 {lse}, 0
            s_cbranch_scc1 {label}_lse_done
            v_log_f32_e32 {logSumExp}, {sum}
            v_fma_f32 {logSumExp}, {logSumExp}, {ln2}, {max}
            """);
        w.StoreFirstLane((w.ElementAddress(lse, w.Row), logSumExp));
        w.Label($"{label}_lse_done");
        string d0 = w.S(), dd = w.V(), db = w.V(), acc = w.V(), o = w.V(), x = w.V(), saved = w.SPair();
        w.L($"""
            s_mov_b32 {d0}, 0
            v_mov_b32_e32 {db}, 0
            v_mov_b32_e32 {acc}, 0
            v_mov_b32_e32 {o}, 0
            v_mov_b32_e32 {x}, 0
            """);
        w.Label($"{label}_dims");
        w.L($"""
            s_cmp_ge_u32 {d0}, {dim}
            s_cbranch_scc1 {label}_dims_end
            v_add_u32_e32 {dd}, {d0}, {w.Tid}
            v_cmp_gt_u32_e32 vcc, {dim}, {dd}
            s_and_saveexec_b64 {saved}, vcc
            v_lshlrev_b32_e32 {db}, 2, {dd}
            v_mov_b32_e32 {acc}, 0
            v_mov_b32_e32 {o}, {db}
            v_mov_b32_e32 {offset}, 0
            s_mov_b32 {s}, 0
            """);
        w.Label($"{label}_acc");
        w.L($"""
            s_cmp_ge_u32 {s}, {splits}
            s_cbranch_scc1 {label}_acc_end
            global_load_dword {m}, {offset}, {pb}{coherent}
            global_load_dword {x}, {o}, {pb} offset:8{coherent}
            {RowWriter.Exp(e, m, shift)}
            v_fma_f32 {acc}, {x}, {e}, {acc}
            v_add_u32_e32 {o}, {stride}, {o}
            v_add_u32_e32 {offset}, {stride}, {offset}
            s_add_u32 {s}, {s}, 1
            s_branch {label}_acc
            """);
        w.Label($"{label}_acc_end");
        w.L($"""
            v_mul_f32_e32 {acc}, {acc}, {inverse}
            global_store_dword {db}, {acc}, {yb}
            s_or_b64 exec, exec, {saved}
            s_add_u32 {d0}, {d0}, 0x{RowThreads:x}
            s_branch {label}_dims
            """);
        w.Label($"{label}_dims_end");
    }

}
