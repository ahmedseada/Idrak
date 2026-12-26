// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Hip;

// HIP's key/value caches of stored rows in GCN (IStoredKeyValueBackend, HipBackend.Stored.cs): rows of bfloat16 values two
// to a word, and rows of int8 codes after their float32 scale (KeyValueLayouts' int8 rows: the scale's word, then the
// codes four to a word). Each write rounds each new key and value row once into its type bit for bit as
// KeyValueLayouts.RoundRows does; the span kernels that read the rows as stored are the attention generator's
// (attention_spans_sb, attention_spans_s8: GcnKernels.Attention.cs with AttentionCache.Brain16, Codes8).
// - kv_write_sb: a word of keys and one of values a work-item (kv_write_h's shape): each float rounded to bfloat16 by
//   integer operations (its high 16 bits rounded to nearest, ties to even, a carry into the exponent the next binade's or
//   infinity; a NaN the quiet NaN of its sign, as the type's described rounding gives it).
// - kv_write_s8: a block a row, the keys' rows then the values': the row's largest magnitude by the block's tree (a NaN
//   carried as the CPU's MathF.Max carries it: the row's first NaN in value order), the scale largest / 127 (correctly
//   rounded), each code round-to-even(x / scale) held to [-127, 127] (0 for a zero scale and for a NaN quotient), four
//   codes a thread. A row's first NaN as the scale: its sign cleared and quieted, as the CPU's division by 127 leaves it.
// - kv_write_s8g: kv_write_s8 over rows of a float32 scale a group of their values (the int8 layout's rows: the groups the
//   row's words less dim / 4, each a power of two G of 4 to 32 values, CodeGroups): each group's largest magnitude and
//   first NaN over its G / 4 threads (RowWriter.ReduceGroups), its scale and codes as kv_write_s8's (the group's first
//   thread writes its scale at word g), the codes from the word after the scales.
//
// | Kernel      | Arguments                                                                | Unit                         | Flops | Bytes |
// |-------------|--------------------------------------------------------------------------|------------------------------|-------|-------|
// | kv_write_sb | keys, values, ckeys, cvalues, pos; stepswords, words, cap, capwords, n   | a word of keys and of values | 0     | 24    |
// | kv_write_s8 | keys, values, ckeys, cvalues, pos; hs, steps, cap, dim, rowwords, n      | a value of a row             | 3     | 5     |
// | kv_write_s8g| as kv_write_s8's (rowwords: the groups' scales and dim / 4 codes' words)  | a value of a row             | 3     | 5     |
internal static partial class GcnKernels
{
    /// <summary>The LDS kv_write_s8 declares: the block tree's two areas of its three arrays (the largest magnitude, the first NaN's index and bits).</summary>
    internal const int StoredWriteLdsBytes = 2 * 1024 * 3;

    /// <summary>The stored rows' write kernels, in the order they join <see cref="All"/> (made on first use: kv_write_s8's division is RowMath's, whose state is another file's static).</summary>
    internal static IReadOnlyList<GcnKernelSource> StoredCache => _storedCache ??= [BrainWrite(), CodesWrite(grouped: false), CodesWrite(grouped: true)];

    private static GcnKernelSource[]? _storedCache;

    // cache[h, pos + t, w] = the bfloat16 pair of keys[h, t, 2w], keys[h, t, 2w + 1], and the values alike (kv_write_h's
    // shape, the bfloat16 rounding).
    private static GcnKernelSource BrainWrite()
    {
        var w = new ElementWriter("kv_write_sb", ["keys", "values", "ckeys", "cvalues", "pos"], ["stepswords", "words", "cap", "capwords", "n"]);
        string stepsWords = w.Scalar("stepswords"), words = w.Scalar("words"), cap = w.Scalar("cap"), capWords = w.Scalar("capwords");
        string pos = w.Position(w.Pointer("pos"));
        string byStepsWords = w.Reciprocal(stepsWords), byWords = w.Reciprocal(words);
        w.Begin();
        var (head, rest) = w.DivMod(w.Item, stepsWords, byStepsWords);
        var (step, word) = w.DivMod(rest, words, byWords);
        string slot = w.V(), inside = w.SPair(), saved = w.SPair(), at = w.V(), t = w.V(), from = w.V();
        w.L($"""
            v_add_u32_e32 {slot}, {pos}, {step}
            v_cmp_gt_u32_e64 {inside}, {cap}, {slot}
            s_and_saveexec_b64 {saved}, {inside}
            s_cbranch_execz .Lbrain_skip
            v_mul_lo_u32 {at}, {head}, {capWords}
            v_mul_lo_u32 {t}, {slot}, {words}
            v_add_u32_e32 {at}, {at}, {t}
            v_add_u32_e32 {at}, {at}, {word}
            v_lshlrev_b32_e32 {at}, 2, {at}
            v_lshlrev_b32_e32 {from}, 3, {w.Item}
            """);
        foreach (var (source, cache) in new[] { ("keys", "ckeys"), ("values", "cvalues") })
        {
            string low = w.V(), high = w.V(), packed = w.V();
            w.L($"""
                global_load_dword {low}, {from}, {w.Pointer(source)}
                global_load_dword {high}, {from}, {w.Pointer(source)} offset:4
                """);
            string lowBits = BrainBits(w.V, w.L, low), highBits = BrainBits(w.V, w.L, high);
            w.L($"""
                v_lshl_or_b32 {packed}, {highBits}, 16, {lowBits}
                global_store_dword {at}, {packed}, {w.Pointer(cache)}
                """);
        }

        w.L($"""
            .Lbrain_skip:
            s_or_b64 exec, exec, {saved}
            """);
        return w.End();
    }

    // The bfloat16 bits (the low 16 of a fresh register) of the float in `x`: its 32 bits plus 0x7fff and its 16th bit,
    // shifted down 16 (round to nearest, ties to even; a carry is the next binade's first number or infinity, the sign in
    // place); a NaN, the quiet NaN of its sign (0x7fc0 or 0xffc0).
    private static string BrainBits(Func<string> v, Action<FormattableString> l, string x)
    {
        string a = v(), odd = v(), rounded = v(), nan = v();
        l($"""
            v_and_b32_e32 {a}, 0x7fffffff, {x}
            v_bfe_u32 {odd}, {x}, 16, 1
            v_add_u32_e32 {rounded}, 0x7fff, {x}
            v_add_u32_e32 {rounded}, {rounded}, {odd}
            v_lshrrev_b32_e32 {rounded}, 16, {rounded}
            v_lshrrev_b32_e32 {nan}, 16, {x}
            v_and_b32_e32 {nan}, 0x8000, {nan}
            v_or_b32_e32 {nan}, 0x7fc0, {nan}
            v_cmp_lt_u32_e32 vcc, 0x7f800000, {a}
            v_cndmask_b32_e32 {rounded}, {rounded}, {nan}, vcc
            """);
        return rounded;
    }

    // An int8 row of the cache (KeyValueLayouts.RoundRows' rounding, see the file's remarks): a block a row r < n = 2 · hs
    // (hs = heads · steps): the keys' row j = r, or the values' j = r - hs, of head j / steps at slot pos + j mod steps (a
    // slot past the capacity not written); thread i takes values 4i to 4i + 3 (dim a multiple of 4, at most 4 · 256).
    // `grouped`: kv_write_s8g, a scale a group of the row's values (CodeGroups from dim and rowwords).
    private static GcnKernelSource CodesWrite(bool grouped)
    {
        var w = new RowWriter(grouped ? "kv_write_s8g" : "kv_write_s8", arrays: 3);
        var a = w.Arguments(["keys", "values", "ckeys", "cvalues", "pos"], ["hs", "steps", "cap", "dim", "rowwords", "n"]);
        string hs = a.Scalar("hs"), steps = a.Scalar("steps"), cap = a.Scalar("cap"), dim = a.Scalar("dim"), rowWords = a.Scalar("rowwords");
        string bits = w.S(), loaded = w.V(), position = w.S(), words = w.S(), largest = w.V(), quad = w.V(), wordAt = w.V();
        var groups = grouped ? CodeGroups(w, dim, rowWords) : default;
        w.L($"""
            s_load_dword {bits}, {a.Pointer("pos")}, 0x0
            v_cvt_u32_f32_e32 {loaded}, {bits}
            v_readfirstlane_b32 {position}, {loaded}
            s_lshr_b32 {words}, {dim}, 2
            v_mov_b32_e32 {largest}, 0x42fe0000
            v_lshlrev_b32_e32 {quad}, 4, {w.Tid}
            v_lshlrev_b32_e32 {wordAt}, 2, {w.Tid}
            v_add_u32_e32 {wordAt}, {(grouped ? groups.CodesAt : "4")}, {wordAt}
            """);
        string bySteps = AttentionReciprocal(w, steps);
        w.BeginRows(a.Scalar("n"));

        // The row's source and its cache slot: the keys' or the values' (scc of one compare picks every pair).
        string j = w.S(), t0 = w.S(), slot = w.S(), index = w.S();
        string source = w.SPair(), target = w.SPair();
        w.L($"""
            s_sub_u32 {t0}, {w.Row}, {hs}
            s_cmp_ge_u32 {w.Row}, {hs}
            s_cselect_b32 {j}, {t0}, {w.Row}
            s_cselect_b64 {source}, {a.Pointer("values")}, {a.Pointer("keys")}
            s_cselect_b64 {target}, {a.Pointer("cvalues")}, {a.Pointer("ckeys")}
            """);
        var (head, step) = AttentionDivMod(w, j, steps, bySteps);
        w.L($"""
            s_add_u32 {slot}, {position}, {step}
            s_cmp_ge_u32 {slot}, {cap}
            s_cbranch_scc1 .Lcodes_row_end
            s_mul_i32 {index}, {head}, {cap}
            s_add_u32 {index}, {index}, {slot}
            """);
        string sourceBase = w.Base(source, w.Product64(j, dim)), targetBase = w.Base(target, w.Product64(index, rowWords));

        CodesRow(w, words, xs =>
        {
            for (int e = 0; e < 4; e++)
            {
                w.L($"global_load_dword {xs[e]}, {quad}, {sourceBase}{AttentionOffset(4 * e)}");
            }
        }, targetBase, largest, wordAt, grouped ? groups : null);
        w.Label(".Lcodes_row_end");
        w.EndRows();
        return w.Source();
    }

    // An int8 row of the cache written at `targetBase` (its scale's word, then its codes four to a word; KeyValueLayouts.
    // RoundRows' rounding): thread i's values 4i to 4i + 3 read by `load` into its registers (under the threads below
    // `words`, dim / 4), the row's largest magnitude and first NaN over the block's tree (CodesCombine: the writer's three
    // arrays), the scale and the codes. `largest` holds 127.0, `wordAt` 4 + 4i (the thread's codes' byte in the row).
    // With `groups` (CodeGroups': a scale a group of G = 2^shift values), each group's largest magnitude and first NaN
    // over its G / 4 threads (RowWriter.ReduceGroups), its scale written by its first thread at word g, `wordAt` the
    // codes' byte after the scales (4 · groups + 4i).
    private static void CodesRow(RowWriter w, string words, Action<string[]> load, string targetBase, string largest, string wordAt,
        (string Groups, string Shift, string CodesAt)? groups = null)
    {
        // This thread's four values, its largest magnitude and its first NaN (index -1 for none), over the block's tree.
        var xs = new string[4];
        string most = w.V(), nanAt = w.V(), nanBits = w.V(), other = w.V(), mine = w.SPair();
        w.L($"""
            v_mov_b32_e32 {most}, 0
            v_mov_b32_e32 {nanAt}, -1
            v_mov_b32_e32 {nanBits}, 0
            v_cmp_gt_u32_e32 vcc, {words}, {w.Tid}
            s_and_saveexec_b64 {mine}, vcc
            """);
        for (int e = 0; e < 4; e++)
        {
            xs[e] = w.V();
        }

        load(xs);

        w.L($"""
            v_max_f32_e64 {most}, |{xs[0]}|, |{xs[1]}|
            v_max_f32_e64 {other}, |{xs[2]}|, |{xs[3]}|
            v_max_f32_e32 {most}, {most}, {other}
            """);
        for (int e = 3; e >= 0; e--)
        {
            string at = w.V();
            w.L($"""
                v_lshl_add_u32 {at}, {w.Tid}, 2, {e}
                v_cmp_u_f32_e32 vcc, {xs[e]}, {xs[e]}
                v_cndmask_b32_e32 {nanAt}, {nanAt}, {at}, vcc
                v_cndmask_b32_e32 {nanBits}, {nanBits}, {xs[e]}, vcc
                """);
        }

        w.L($"s_or_b64 exec, exec, {mine}");
        string threads = groups is not null ? w.S() : "";
        if (groups is { } form)
        {
            w.L($"s_sub_u32 {threads}, {form.Shift}, 2");                     // log2 of a group's threads: G / 4
            w.ReduceGroups(CodesCombine, threads, most, nanAt, nanBits);
        }
        else
        {
            w.Reduce(CodesCombine, most, nanAt, nanBits);
        }

        // The scale: largest / 127, or the row's first NaN (its sign cleared, quieted); written by the first thread.
        string scale = w.V(), quiet = w.V();
        RowMath(w, pw => pw.Div(scale, most, largest));
        w.L($"""
            v_and_b32_e32 {quiet}, 0x7fffffff, {nanBits}
            v_or_b32_e32 {quiet}, 0x400000, {quiet}
            v_cmp_ne_u32_e32 vcc, -1, {nanAt}
            v_cndmask_b32_e32 {scale}, {scale}, {quiet}, vcc
            """);
        if (groups is not null)
        {
            // The group's scale, by its first thread, at the row's word g (this thread's group: i >> log2 of its threads).
            string group = w.V(), lead = w.V(), first = w.SPair(), within = w.SPair(), saved = w.SPair();
            w.L($"""
                v_lshrrev_b32_e32 {group}, {threads}, {w.Tid}
                v_lshlrev_b32_e32 {lead}, {threads}, {group}
                v_cmp_eq_u32_e64 {first}, {lead}, {w.Tid}
                v_cmp_gt_u32_e64 {within}, {words}, {w.Tid}
                s_and_b64 vcc, {first}, {within}
                s_and_saveexec_b64 {saved}, vcc
                v_lshlrev_b32_e32 {group}, 2, {group}
                global_store_dword {group}, {scale}, {targetBase}
                s_or_b64 exec, exec, {saved}
                """);
        }
        else
        {
            w.StoreFirstLane((targetBase, scale));
        }

        // The codes: round-to-even(x / scale) held to [-127, 127] (a NaN quotient 0; a zero scale every code 0), four to
        // a word after the scale's.
        string packed = w.V(), zeroScale = w.SPair(), mineAgain = w.SPair();
        w.L($"""
            v_cmp_eq_f32_e64 {zeroScale}, 0, {scale}
            v_cmp_gt_u32_e32 vcc, {words}, {w.Tid}
            s_and_saveexec_b64 {mineAgain}, vcc
            """);
        var cs = new string[4];
        for (int e = 0; e < 4; e++)
        {
            cs[e] = w.V();
            string quotient = w.V();
            RowMath(w, pw => pw.Div(quotient, xs[e], scale));
            w.L($"""
                v_rndne_f32_e32 {quotient}, {quotient}
                v_cvt_i32_f32_e32 {cs[e]}, {quotient}
                v_max_i32_e32 {cs[e]}, 0xffffff81, {cs[e]}
                v_min_i32_e32 {cs[e]}, 0x7f, {cs[e]}
                v_cndmask_b32_e64 {cs[e]}, {cs[e]}, 0, {zeroScale}
                v_and_b32_e32 {cs[e]}, 0xff, {cs[e]}
                """);
        }

        w.L($"""
            v_lshl_or_b32 {packed}, {cs[1]}, 8, {cs[0]}
            v_lshl_or_b32 {packed}, {cs[2]}, 16, {packed}
            v_lshl_or_b32 {packed}, {cs[3]}, 24, {packed}
            global_store_dword {wordAt}, {packed}, {targetBase}
            s_or_b64 exec, exec, {mineAgain}
            """);
    }

    // Rows of int8 codes after a float32 scale a group of their values (AttentionCache.Codes8Groups, kv_write_s8g,
    // norm_rope_heads_s8g), from a row's values `dim` and words `rowWords` (scalars), once a call into fresh scalar
    // registers: the groups (rowWords - dim / 4), log2 of a group's values (the power of two G with dim / G = groups) and
    // the codes' first byte (4 · groups).
    private static (string Groups, string Shift, string CodesAt) CodeGroups(RowWriter w, string dim, string rowWords)
    {
        string groups = w.S(), shift = w.S(), t = w.S(), codesAt = w.S(), label = w.NewLabel();
        w.L($"""
            s_lshr_b32 {t}, {dim}, 2
            s_sub_u32 {groups}, {rowWords}, {t}
            s_lshl_b32 {codesAt}, {groups}, 2
            s_mov_b32 {shift}, 2
            """);
        w.Label(label);
        w.L($"""
            s_lshr_b32 {t}, {dim}, {shift}
            s_cmp_gt_u32 {t}, {groups}
            s_cbranch_scc0 {label}_end
            s_add_u32 {shift}, {shift}, 1
            s_branch {label}
            """);
        w.Label(label + "_end");
        return (groups, shift, codesAt);
    }

    // A step's end in a dot product over int8 rows of a scale a group (`d` the step's first dimension, a scalar): where the
    // step ends a group ((d + 4) & mask == 0, mask G - 1), each pair's dot times the group's scale (word d >> shift of the
    // row at byte `rowAt` from `rowBase`) added into its total, the dot then 0. `label` the skip's, once a kernel.
    private static void GroupDotEnd(RowWriter w, string d, string shift, string mask, string rowAt, string rowBase, (string Dot, string Total)[] sums, string label)
    {
        string t = w.S(), at = w.V(), scale = w.V();
        w.L($"""
            s_add_u32 {t}, {d}, 4
            s_and_b32 {t}, {t}, {mask}
            s_cmp_lg_u32 {t}, 0
            s_cbranch_scc1 {label}
            s_lshr_b32 {t}, {d}, {shift}
            s_lshl_b32 {t}, {t}, 2
            v_add_u32_e32 {at}, {t}, {rowAt}
            global_load_dword {scale}, {at}, {rowBase}
            """);
        foreach (var (dot, total) in sums)
        {
            w.L($"v_fma_f32 {total}, {dot}, {scale}, {total}");
            w.L($"v_mov_b32_e32 {dot}, 0");
        }

        w.Label(label);
    }

    // kv_write_s8's tree step: the larger magnitude; the first NaN (the smaller index, -1 for none, as unsigned) with its bits.
    private static string CodesCombine(RowWriter writer, string[] held, string[] other) => AttentionText($"""
        v_max_f32_e32 {held[0]}, {held[0]}, {other[0]}
        v_cmp_lt_u32_e32 vcc, {other[1]}, {held[1]}
        v_cndmask_b32_e32 {held[1]}, {held[1]}, {other[1]}, vcc
        v_cndmask_b32_e32 {held[2]}, {held[2]}, {other[2]}, vcc
        """);
}
