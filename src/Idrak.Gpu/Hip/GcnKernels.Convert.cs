// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Hip;

// HIP's copies between element types in GCN (Backend.Copy where x's and y's types differ, HipBackend.Convert.cs): the
// conversions the library makes, each value a work-item (grid-stride), its bits the CPU's copy (CpuBackend.CopyValues: x
// read through its type in float64, written through y's), by integer operations where a float's rounding or NaN is the
// point:
// - convert_f32_f16, convert_f32_bf16: a float rounded to nearest, ties to even (float16's subnormals, its overflow from
//   65520 to infinity; bfloat16 by its high 16 bits), a NaN the plain quiet NaN of its sign (the types' described
//   rounding, WideNumber's), stored as 16 bits (an odd count leaves the last word's other half as it was).
// - convert_f16_f32, convert_bf16_f32: a 16-bit value (its word read whole: half i of word i / 2) widened exactly (a
//   float16 subnormal through its significand times 2^-24, exact); a NaN code as the CPU's float64 read gives it, .NET's
//   NaN with the code's sign flipped (a positive code 0xffc00000, a negative one 0x7fc00000).
// - convert_f32_i32: to nearest, ties to even, past int32's range its largest or smallest, a NaN 0 (WideNumber's integer).
// - convert_i32_f32: an int32 to the nearest float, ties to even (v_cvt_f32_i32, the CPU's float64 then float32: one
//   rounding, an int32 exact in float64).
//
// | Kernel           | Arguments | Unit  | Flops | Bytes |
// |------------------|-----------|-------|-------|-------|
// | convert_f32_f16  | x, y; n   | value | 0     | 6     |
// | convert_f32_bf16 | x, y; n   | value | 0     | 6     |
// | convert_f16_f32  | x, y; n   | value | 0     | 6     |
// | convert_bf16_f32 | x, y; n   | value | 0     | 6     |
// | convert_f32_i32  | x, y; n   | value | 1     | 8     |
// | convert_i32_f32  | x, y; n   | value | 1     | 8     |
internal static partial class GcnKernels
{
    /// <summary>The conversion kernels, in the order they join <see cref="All"/> (made on first use).</summary>
    internal static IReadOnlyList<GcnKernelSource> Conversions => _conversions ??=
    [
        ToSixteen("convert_f32_f16", brain: false), ToSixteen("convert_f32_bf16", brain: true), FromSixteen("convert_f16_f32", brain: false),
        FromSixteen("convert_bf16_f32", brain: true), ToInt32(), FromInt32(),
    ];

    private static GcnKernelSource[]? _conversions;

    // y[i] (16 bits) = x[i] rounded to float16 or bfloat16 as the type's described rounding gives it.
    private static GcnKernelSource ToSixteen(string name, bool brain)
    {
        var w = new ElementWriter(name, ["x", "y"], ["n"]);
        w.Begin();
        string from = w.V(), to = w.V(), value = w.V();
        w.L($"""
            v_lshlrev_b32_e32 {from}, 2, {w.Item}
            v_lshlrev_b32_e32 {to}, 1, {w.Item}
            global_load_dword {value}, {from}, {w.Pointer("x")}
            """);
        string bits = brain ? BrainBits(w.V, w.L, value) : HalfBits(w.V, w.SPair, w.L, value, payload: false);
        w.L($"global_store_short {to}, {bits}, {w.Pointer("y")}");
        return w.End();
    }

    // y[i] = the float32 of x's 16-bit value i (exact; a NaN code as the CPU reads it).
    private static GcnKernelSource FromSixteen(string name, bool brain)
    {
        var w = new ElementWriter(name, ["x", "y"], ["n"]);
        w.Begin();
        string word = w.V(), at = w.V(), shift = w.V(), code = w.V(), to = w.V(), sign = w.V(), bits = w.V(), nan = w.V();
        w.L($"""
            v_lshrrev_b32_e32 {at}, 1, {w.Item}
            v_lshlrev_b32_e32 {at}, 2, {at}
            global_load_dword {word}, {at}, {w.Pointer("x")}
            v_and_b32_e32 {shift}, 1, {w.Item}
            v_lshlrev_b32_e32 {shift}, 4, {shift}
            v_bfe_u32 {code}, {word}, {shift}, 16
            v_lshlrev_b32_e32 {to}, 2, {w.Item}
            v_and_b32_e32 {sign}, 0x8000, {code}
            v_lshlrev_b32_e32 {sign}, 16, {sign}
            v_xor_b32_e32 {nan}, 0xffc00000, {sign}
            """);
        if (brain)
        {
            // bfloat16: binary32's high half; a NaN (exponent all ones, a significand) the CPU's.
            string magnitude = w.V();
            w.L($"""
                v_lshlrev_b32_e32 {bits}, 16, {code}
                v_and_b32_e32 {magnitude}, 0x7fffffff, {bits}
                v_cmp_lt_u32_e32 vcc, 0x7f800000, {magnitude}
                v_cndmask_b32_e32 {bits}, {bits}, {nan}, vcc
                """);
        }
        else
        {
            // float16: a normal's exponent rebased (+112) and significand moved up 13; a subnormal or zero its significand
            // times 2^-24 (exact); 0x7c00 infinity, past it a NaN; the sign put back.
            string magnitude = w.V(), small = w.V(), infinity = w.V();
            w.L($"""
                v_and_b32_e32 {magnitude}, 0x7fff, {code}
                v_lshlrev_b32_e32 {bits}, 13, {magnitude}
                v_add_u32_e32 {bits}, 0x38000000, {bits}
                v_cvt_f32_u32_e32 {small}, {magnitude}
                v_mul_f32_e32 {small}, 0x33800000, {small}
                v_cmp_gt_u32_e32 vcc, 0x400, {magnitude}
                v_cndmask_b32_e32 {bits}, {bits}, {small}, vcc
                v_mov_b32_e32 {infinity}, 0x7f800000
                v_cmp_le_u32_e32 vcc, 0x7c00, {magnitude}
                v_cndmask_b32_e32 {bits}, {bits}, {infinity}, vcc
                v_or_b32_e32 {bits}, {bits}, {sign}
                v_cmp_lt_u32_e32 vcc, 0x7c00, {magnitude}
                v_cndmask_b32_e32 {bits}, {bits}, {nan}, vcc
                """);
        }

        w.L($"global_store_dword {to}, {bits}, {w.Pointer("y")}");
        return w.End();
    }

    // y[i] (int32) = x[i] to nearest, ties to even, held to int32's range, a NaN 0.
    private static GcnKernelSource ToInt32()
    {
        var w = new ElementWriter("convert_f32_i32", ["x", "y"], ["n"]);
        w.Begin();
        string at = w.V(), value = w.V(), rounded = w.V(), code = w.V(), most = w.V(), least = w.V();
        w.L($"""
            v_lshlrev_b32_e32 {at}, 2, {w.Item}
            global_load_dword {value}, {at}, {w.Pointer("x")}
            v_rndne_f32_e32 {rounded}, {value}
            v_cvt_i32_f32_e32 {code}, {rounded}
            v_mov_b32_e32 {most}, 0x7fffffff
            v_mov_b32_e32 {least}, 0x80000000
            v_cmp_le_f32_e32 vcc, 0x4f000000, {rounded}
            v_cndmask_b32_e32 {code}, {code}, {most}, vcc
            v_cmp_gt_f32_e32 vcc, 0xcf000000, {rounded}
            v_cndmask_b32_e32 {code}, {code}, {least}, vcc
            v_cmp_u_f32_e32 vcc, {value}, {value}
            v_cndmask_b32_e64 {code}, {code}, 0, vcc
            global_store_dword {at}, {code}, {w.Pointer("y")}
            """);
        return w.End();
    }

    // y[i] = the float nearest int32 x[i], ties to even.
    private static GcnKernelSource FromInt32()
    {
        var w = new ElementWriter("convert_i32_f32", ["x", "y"], ["n"]);
        w.Begin();
        string at = w.V(), value = w.V();
        w.L($"""
            v_lshlrev_b32_e32 {at}, 2, {w.Item}
            global_load_dword {value}, {at}, {w.Pointer("x")}
            v_cvt_f32_i32_e32 {value}, {value}
            global_store_dword {at}, {value}, {w.Pointer("y")}
            """);
        return w.End();
    }
}
