// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// The float16 key/value cache's operations (VulkanKernels.Half.cs): a float rounded to the nearest float16 by integer
// operations alone (bit for bit on every device, whatever the rounding of its own conversions), two such values packed
// into a word, and the values of a word widened back (GLSL.std.450's UnpackHalf2x16, exact). Nothing here needs an
// optional feature: the cache's words are 32-bit, as every storage of the floor (Vulkan 1.1).
internal sealed partial class KernelBuilder
{
    /// <summary>
    /// The float16 bits (the low 16 bits of an unsigned word) of <paramref name="x"/> rounded to nearest, ties to even,
    /// computed with integer operations: what .NET's (Half) conversion gives for every float (overflow from 65520 on to
    /// infinity, float16 subnormals rounded at their own unit, a NaN to the quiet NaN of its sign and leading payload bits).
    /// </summary>
    public Val HalfBits(Val x)
    {
        Expect(x, ScalarKind.Float);
        var u = x.AsInt();
        var a = u & 0x7FFFFFFF;                                            // the magnitude's bits
        var sign = (u >> 16) & 0x8000;

        // A float16 normal number (from 2^-14): the exponent rebased and the 13 dropped bits rounded, ties to the even
        // last bit (a carry into the exponent is the next binade's first number).
        var normal = ((a + 0xFFF + ((a >> 13) & 1)) >> 13) - 0x1C000;

        // A float16 subnormal (or zero): the significand with its leading bit, shifted to units of 2^-24 and rounded the
        // same way (a shift of 31 leaves 0: everything below 2^-25 and zero; clamped so every shift is defined where the
        // number is not a subnormal and this result is not taken).
        var shift = Clamp(126 - (a >> 23), Int(1), Int(31));
        var significand = (a & 0x7FFFFF) | 0x800000;
        var kept = significand.ShiftRight(shift);
        var dropped = significand & (Int(1).ShiftLeft(shift) - 1);
        var halfway = Int(1).ShiftLeft(shift - 1);
        var up = (dropped > halfway) | (dropped.Eq(halfway) & (kept & 1).Eq(1));
        var subnormal = kept + Select(up, Int(1), Int(0));

        var nan = ((a >> 13) & 0x3FF) | 0x7E00;
        var bits = Select(a > 0x7F800000, nan, Select(a >= 0x477FF000, Int(0x7C00), Select(a >= 0x38800000, normal, subnormal)));
        return (bits | sign).AsUInt();
    }

    /// <summary><paramref name="low"/> and <paramref name="high"/> rounded to float16 (<see cref="HalfBits"/>) into one word: low in bits 0 to 15.</summary>
    public Val PackHalves(Val low, Val high) => HalfBits(low) | HalfBits(high) << 16;

    /// <summary>The float16 number in half <paramref name="parity"/> (0: bits 0 to 15, 1: bits 16 to 31) of <paramref name="word"/>, widened (exact).</summary>
    public Val HalfOf(Val word, Val parity) => UnpackHalf2x16(word.AsUInt().ShiftRight(parity.ShiftLeft(Int(4)))).Low;

    // ------------------------------------------------------------------ the attention lane's matrices (VulkanKernels.HalfCoop.cs)

    /// <summary>
    /// Loads an accumulator-type matrix (<paramref name="type"/>: 32-bit floats) from the float array
    /// <paramref name="source"/>, row-major from element <paramref name="offset"/>, rows <paramref name="stride"/> apart.
    /// Every invocation of the subgroup must take part.
    /// </summary>
    public uint MatrixLoadFloat(uint type, SharedArray source, Val offset, int stride) =>
        _m.Value(SpirvOp.CooperativeMatrixLoadKHR, type, source.Pointer(offset), _m.ConstantUInt(0), _m.ConstantUInt((uint)stride));   // RowMajorKHR

    /// <summary>
    /// local = local ⊙ <paramref name="factors"/> + <paramref name="addend"/> (a local of the same accumulator type
    /// <paramref name="type"/>), element by element in float32 arithmetic (each operation rounded, not the matrix units' sums).
    /// </summary>
    public void MatrixScaleAdd(uint local, uint type, uint factors, uint addend)
    {
        uint value = _m.Value(SpirvOp.Load, type, local);
        uint scaled = _m.Value(SpirvOp.FMul, type, value, factors);
        _m.Code(SpirvOp.Store, local, _m.Value(SpirvOp.FAdd, type, scaled, _m.Value(SpirvOp.Load, type, addend)));
    }
}
