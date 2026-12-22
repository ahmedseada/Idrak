// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Hip;

// HIP's float16 key/value cache in GCN (IHalfKeyValueBackend, HipBackend.Half.cs): each key and value rounded once to
// float16 as it is written, two to a word of the cache's rows ([heads, capacity, dim / 2] words, value 2w in bits 0 to 15,
// value 2w + 1 in bits 16 to 31), and every attention over the cache reading those words as stored, each value widened in
// a register (v_cvt_f32_f16, exact): no path makes a wider copy of the cache.
// - kv_write_h: cache[h, pos + t, w] = keys[h, t, 2w] and keys[h, t, 2w + 1] rounded to float16, and the values alike (one
//   word of keys and one of values a work-item; slots past the capacity are not written). The rounding is integer
//   operations alone (HalfBits, Vulkan's KernelBuilder.HalfBits): what .NET's (Half) conversion gives for every float, bit
//   for bit on every device whatever its own conversion's mode: ties to even, float16 subnormals rounded at their own unit,
//   overflow from 65520 on to infinity, a NaN to the quiet NaN of its sign and leading payload bits.
// - attention_decode_h, attention_spans_h: GcnKernels.Attention.cs's generator in its float16 form (AttentionRows with
//   half): the same arithmetic in the same order over the widened values.
//
// For the profile's labels and --bench-hip's rates (HipBackend.Cost):
//
// | Kernel     | Arguments                                                            | Unit                         | Flops | Bytes |
// |------------|----------------------------------------------------------------------|------------------------------|-------|-------|
// | kv_write_h | keys, values, ckeys, cvalues, pos; stepswords, words, cap, capwords, n | a word of keys and of values | 0     | 24    |
internal static partial class GcnKernels
{
    // cache[h, pos + t, w] = the float16 pair of keys[h, t, 2w], keys[h, t, 2w + 1], and the values alike: one word of each a
    // work-item i = (h · steps + t) · words + w (stepswords = steps · words, capwords = capacity · words, n = heads · stepswords).
    private static GcnKernelSource HalfWrite()
    {
        var w = new ElementWriter("kv_write_h", ["keys", "values", "ckeys", "cvalues", "pos"], ["stepswords", "words", "cap", "capwords", "n"]);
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
            s_cbranch_execz .Lhalf_skip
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
            string lowBits = HalfBits(w.V, w.SPair, w.L, low), highBits = HalfBits(w.V, w.SPair, w.L, high);
            w.L($"""
                v_lshl_or_b32 {packed}, {highBits}, 16, {lowBits}
                global_store_dword {at}, {packed}, {w.Pointer(cache)}
                """);
        }

        w.L($"""
            .Lhalf_skip:
            s_or_b64 exec, exec, {saved}
            """);
        return w.End();
    }

    // The float16 bits (the low 16 of a fresh register) of the float in `x`, rounded to nearest, ties to even, by integer
    // operations alone (see the file's remarks): a normal float16 (from 2^-14) rebases the exponent and rounds the 13 dropped
    // bits to the even last one (a carry is the next binade's first number); a subnormal (or zero) shifts the significand
    // with its leading bit to units of 2^-24 and rounds it the same way (a shift held to [1, 31]: 31 leaves 0, everything
    // below 2^-25); 65520 and past, infinity; a NaN, the quiet NaN of its payload's leading bits (.NET's (Half)), or with
    // `payload` false the plain quiet NaN (the type's described rounding, a copy into float16's type); the sign put back.
    // The writer's registers and lines come as its methods (`v` a fresh vector register, `pair` a fresh scalar pair, `l`
    // lines), so an element or a row kernel writes it.
    private static string HalfBits(Func<string> v, Func<string> pair, Action<FormattableString> l, string x, bool payload = true)
    {
        string a = v(), sign = v(), odd = v(), normal = v(), shift = v(), significand = v(), kept = v(), mask = v(), dropped = v();
        string halfway = v(), last = v(), up = v(), subnormal = v(), nan = v(), infinity = v(), bits = v();
        string above = pair(), tie = pair(), lastOdd = pair();
        l($"""
            v_and_b32_e32 {a}, 0x7fffffff, {x}
            v_lshrrev_b32_e32 {sign}, 16, {x}
            v_and_b32_e32 {sign}, 0x8000, {sign}
            v_bfe_u32 {odd}, {a}, 13, 1
            v_add_u32_e32 {normal}, 0xfff, {a}
            v_add_u32_e32 {normal}, {normal}, {odd}
            v_lshrrev_b32_e32 {normal}, 13, {normal}
            v_subrev_u32_e32 {normal}, 0x1c000, {normal}
            v_lshrrev_b32_e32 {shift}, 23, {a}
            v_sub_u32_e32 {shift}, 0x7e, {shift}
            v_max_i32_e32 {shift}, 1, {shift}
            v_min_i32_e32 {shift}, 31, {shift}
            v_and_b32_e32 {significand}, 0x7fffff, {a}
            v_or_b32_e32 {significand}, 0x800000, {significand}
            v_lshrrev_b32_e32 {kept}, {shift}, {significand}
            v_lshlrev_b32_e64 {mask}, {shift}, 1
            v_add_u32_e32 {mask}, -1, {mask}
            v_and_b32_e32 {dropped}, {significand}, {mask}
            v_lshrrev_b32_e32 {halfway}, 1, {mask}
            v_add_u32_e32 {halfway}, 1, {halfway}
            v_cmp_gt_u32_e64 {above}, {dropped}, {halfway}
            v_cmp_eq_u32_e64 {tie}, {dropped}, {halfway}
            v_and_b32_e32 {last}, 1, {kept}
            v_cmp_ne_u32_e64 {lastOdd}, 0, {last}
            s_and_b64 {tie}, {tie}, {lastOdd}
            s_or_b64 {above}, {above}, {tie}
            v_cndmask_b32_e64 {up}, 0, 1, {above}
            v_add_u32_e32 {subnormal}, {kept}, {up}
            {(payload ? $"v_bfe_u32 {nan}, {a}, 13, 10\nv_or_b32_e32 {nan}, 0x7e00, {nan}" : $"v_mov_b32_e32 {nan}, 0x7e00")}
            v_mov_b32_e32 {infinity}, 0x7c00
            v_cmp_le_u32_e32 vcc, 0x38800000, {a}
            v_cndmask_b32_e32 {bits}, {subnormal}, {normal}, vcc
            v_cmp_le_u32_e32 vcc, 0x477ff000, {a}
            v_cndmask_b32_e32 {bits}, {bits}, {infinity}, vcc
            v_cmp_lt_u32_e32 vcc, 0x7f800000, {a}
            v_cndmask_b32_e32 {bits}, {bits}, {nan}, vcc
            v_or_b32_e32 {bits}, {bits}, {sign}
            """);
        return bits;
    }
}
