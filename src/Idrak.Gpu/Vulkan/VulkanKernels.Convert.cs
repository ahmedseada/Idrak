// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// A copy between element types on the device (VulkanBackend.Convert.cs): each value read as the host reads it into float64
// and written as the host writes it (CpuBackend.CopyValues), so the bits are the host's. Integer arithmetic on 32-bit words
// only (no float64, no 64-bit integers, no float conversion whose rounding or subnormals the driver decides): it runs on
// every Vulkan device.
internal static partial class VulkanKernels
{
    /// <summary>
    /// y[i] = x[i] written in y's type, an invocation a word of y (a value of 8 bytes: an invocation a value). Each side's
    /// type is a field of bits (<c>from</c>, <c>to</c>): its form in bits 0-3 (0 binary32, also a storage of floats; 1
    /// binary64; 2 an integer; 3 a float of 8 or 16 bits), its bytes in 4-7, signed 8, subnormals 9, specials 10-11 (0
    /// none, 1 IEEE's, 2 the all-ones code a NaN), a NaN's code taking the sign 12, the exponent's bits 16-23 and the
    /// mantissa's 24-31; and its exponent bias (<c>fbias</c>, <c>tbias</c>). Each value is unpacked exactly (sign, class,
    /// the leading bit's exponent and a 64-bit significand in two words; a NaN's float64 bits), as the host's read into
    /// float64 gives it: binary32 widened (a NaN quieted, its payload and sign kept, as x86's conversion), binary64 as it is,
    /// an integer exactly (64 bits rounded to 53, to nearest, ties to even), a small float by its fields (a NaN the host's
    /// double.NaN, negated where the code is negative). The write rounds the unpacked value to nearest, ties to even, as the
    /// host's: binary32 as x86's conversion (subnormals kept, past the range infinity, a NaN quieted with its payload's top
    /// bits and sign), binary64 exactly, an integer held to its range (a NaN 0), a small float as WideNumber.Float with the
    /// destination's codes the host gives (<c>largest</c>; <c>overE</c>, <c>overHi</c>, <c>overLo</c>: the magnitude past
    /// which a value is out of range, as its exponent and significand; <c>inf</c> its code, <c>nan</c> a NaN's, <c>sign</c>
    /// the sign's bit, <c>zero</c> and <c>zeroNeg</c> a zero's; <c>flags</c> bit 0: the largest is positive). A word of y
    /// holding values past n keeps those bytes.
    /// </summary>
    internal static SpirvKernel ConvertValues(int width)
    {
        var k = new KernelBuilder("convert_values", width);
        var (x, y) = (k.Buffer("x"), k.Buffer("y"));
        var n = k.PushInt("n");
        var (from, fbias, to, tbias) = (k.PushUInt("from"), k.PushInt("fbias"), k.PushUInt("to"), k.PushInt("tbias"));
        var (largest, overE, overHi, overLo) = (k.PushUInt("largest"), k.PushInt("overE"), k.PushUInt("overHi"), k.PushUInt("overLo"));
        var (infCode, nanCode, signBit) = (k.PushUInt("inf"), k.PushUInt("nan"), k.PushUInt("sign"));
        var (zero, zeroNeg, flags) = (k.PushUInt("zero"), k.PushUInt("zeroNeg"), k.PushInt("flags"));
        var u0 = k.UInt(0);

        Val Field(Val side, int offset, int count) => k.BitFieldUExtract(side, offset, count).AsInt();
        var (fromForm, fromBytes, fromSigned) = (Field(from, 0, 4), Field(from, 4, 4), Field(from, 8, 1).Ne(0));
        var (toForm, toBytes, toSigned) = (Field(to, 0, 4), Field(to, 4, 4), Field(to, 8, 1).Ne(0));

        // ---- 64-bit words as (high, low): SPIR-V shifts only take amounts below 32, so each part is selected.
        (Val Hi, Val Lo) Shr(Val hi, Val lo, Val s)                       // s in [0, ∞): 64 and past give 0
        {
            var a = s & 31;
            var carry = k.Select(a.Eq(0), u0, hi.ShiftLeft((32 - a) & 31));
            var high = hi.ShiftRight(a);
            var wide = s >= 32;
            return (k.Select(wide, u0, high), k.Select(s >= 64, u0, k.Select(wide, high, lo.ShiftRight(a) | carry)));
        }

        (Val Hi, Val Lo) Shl(Val hi, Val lo, Val s)                       // s in [0, 63]
        {
            var a = s & 31;
            var carry = k.Select(a.Eq(0), u0, lo.ShiftRight((32 - a) & 31));
            var low = lo.ShiftLeft(a);
            var wide = s >= 32;
            return (k.Select(wide, low, hi.ShiftLeft(a) | carry), k.Select(wide, u0, low));
        }

        Val Bit(Val hi, Val lo, Val i) => k.BitFieldUExtract(k.Select(i >= 32, hi, lo), (i & 31).AsInt(), k.Int(1));   // i in [0, 63]

        // The low `c` bits (c in [0, 64]) not all zero.
        Val LowNonzero(Val hi, Val lo, Val c)
        {
            Val Mask(Val bits) => k.Select(bits >= 32, k.UInt(uint.MaxValue), k.UInt(1).ShiftLeft(bits & 31) - 1);   // bits in [0, 32]
            return ((lo & Mask(k.Min(c, k.Int(32)))) | (hi & Mask(k.Clamp(c - 32, k.Int(0), k.Int(32))))).Ne(0);
        }

        Val Msb(Val hi, Val lo) => k.Select(hi.Ne(0), k.FindMsb(hi).AsInt() + 32, k.FindMsb(lo).AsInt());

        // ---- the value read: sign, class (0 zero, 1 finite, 2 infinite, 3 NaN), the leading bit's exponent, the
        // significand (its leading one at bit 63), a NaN's float64 bits
        var neg = k.Local(u0);
        var kind = k.Local(k.Int(1));
        var e = k.Local(k.Int(0));
        var (sh, sl) = (k.Local(u0), k.Local(u0));
        var (nh, nl) = (k.Local(u0), k.Local(u0));
        var (rh, rl) = (k.Local(u0), k.Local(u0));                       // the code written (its low bytes stored)

        // A nonzero 64-bit magnitude, its leading bit's exponent `scale` above its lowest bit's.
        void Normalized(Val hi, Val lo, Val scale)
        {
            var m = Msb(hi, lo);
            e.V = m + scale;
            var (h, l) = Shl(hi, lo, 63 - m);
            (sh.V, sl.V) = (h, l);
        }

        void Read(Val lo, Val hi)
        {
            (neg.V, kind.V, e.V, sh.V, sl.V, nh.V, nl.V) = (u0, k.Int(1), k.Int(0), u0, u0, u0, u0);
            k.If(fromForm.Eq(0), () =>
            {
                // binary32
                var (exp, man) = (k.BitFieldUExtract(lo, 23, 8), lo & 0x7FFFFF);
                neg.V = lo >> 31;
                k.If(exp.Eq(255), () =>
                {
                    kind.V = k.Select(man.Eq(0), k.Int(2), k.Int(3));
                    (nh.V, nl.V) = ((lo & k.UInt(0x80000000)) | k.UInt(0x7FF80000) | (man >> 3), man << 29);
                }, () => k.If(exp.Eq(0), () =>
                {
                    kind.V = k.Select(man.Eq(0), k.Int(0), k.Int(1));
                    k.If(man.Ne(0), () => Normalized(u0, man, k.Int(-149)));
                }, () =>
                {
                    e.V = exp.AsInt() - 127;
                    (sh.V, sl.V) = ((man | 0x800000) << 8, u0);
                }));
            }, () => k.If(fromForm.Eq(1), () =>
            {
                // binary64
                var (exp, high) = (k.BitFieldUExtract(hi, 20, 11), hi & 0xFFFFF);
                var empty = (high | lo).Eq(0);
                neg.V = hi >> 31;
                k.If(exp.Eq(0x7FF), () =>
                {
                    kind.V = k.Select(empty, k.Int(2), k.Int(3));
                    (nh.V, nl.V) = (hi, lo);
                }, () => k.If(exp.Eq(0), () =>
                {
                    kind.V = k.Select(empty, k.Int(0), k.Int(1));
                    k.If(!empty, () => Normalized(high, lo, k.Int(-1074)));
                }, () =>
                {
                    e.V = exp.AsInt() - 1023;
                    var (h, l) = Shl(high | 0x100000, lo, k.Int(11));
                    (sh.V, sl.V) = (h, l);
                }));
            }, () => k.If(fromForm.Eq(2), () =>
            {
                // an integer of 8, 16, 32 or 64 bits, its magnitude (64 bits rounded to 53, as the host's conversion)
                var bits = fromBytes * 8;
                var (vh, vl) = (k.Local(hi), k.Local(lo));
                k.If(fromBytes < 8, () =>
                {
                    var value = k.Select(fromSigned, k.BitFieldSExtract(lo, k.Int(0), bits), lo);
                    (vh.V, vl.V) = (k.Select(fromSigned, value.AsInt().ShiftRight(k.Int(31)).AsUInt(), u0), value);
                });
                var negative = fromSigned & (vh.V >> 31).Ne(0);
                neg.V = k.Select(negative, k.UInt(1), u0);
                k.If(negative, () =>
                {
                    var low = !vl.V + 1;
                    (vh.V, vl.V) = (!vh.V + k.Select(low.Eq(0), k.UInt(1), u0), low);
                });
                var empty = (vh.V | vl.V).Eq(0);
                kind.V = k.Select(empty, k.Int(0), k.Int(1));
                k.If(!empty, () =>
                {
                    Normalized(vh.V, vl.V, k.Int(0));
                    k.If(fromBytes.Eq(8), () =>
                    {
                        var low = sl.V;
                        var up = k.BitFieldUExtract(low, 10, 1).Ne(0) & ((low & 0x3FF).Ne(0) | k.BitFieldUExtract(low, 11, 1).Ne(0));
                        var kept = low & k.UInt(0xFFFFF800);
                        var raised = kept + k.Select(up, k.UInt(0x800), u0);
                        var carried = up & raised.Eq(0);
                        var high = sh.V + k.Select(carried, k.UInt(1), u0);
                        var over = carried & high.Eq(0);
                        sl.V = raised;
                        sh.V = k.Select(over, k.UInt(0x80000000), high);
                        e.V = e.V + k.Select(over, k.Int(1), k.Int(0));
                    });
                });
            }, () =>
            {
                // a small float by its fields
                var (exponent, mantissa) = (Field(from, 16, 8), Field(from, 24, 8));
                var specials = Field(from, 10, 2);
                var total = fromBytes * 8;
                var magnitudeBits = total - k.Select(fromSigned, k.Int(1), k.Int(0));
                var negative = fromSigned & (lo.ShiftRight(total - 1) & 1).Ne(0);
                var magnitude = k.BitFieldUExtract(lo, k.Int(0), magnitudeBits);
                var (ef, mf) = (k.BitFieldUExtract(magnitude, mantissa, exponent), k.BitFieldUExtract(magnitude, k.Int(0), mantissa));
                var allOnes = k.UInt(1).ShiftLeft(magnitudeBits) - 1;
                var infinite = specials.Eq(1) & ef.Eq(k.UInt(1).ShiftLeft(exponent) - 1);
                var nan = infinite & mf.Ne(0) | specials.Eq(2) & magnitude.Eq(allOnes);
                neg.V = k.Select(negative, k.UInt(1), u0);
                k.If(nan, () =>
                {
                    kind.V = k.Int(3);
                    nh.V = k.Select(negative, k.UInt(0x7FF80000), k.UInt(0xFFF80000));
                    neg.V = k.Select(negative, u0, k.UInt(1));                // the host's double.NaN is negative
                }, () => k.If(infinite, () => kind.V = k.Int(2), () =>
                {
                    var subnormal = Field(from, 9, 1).Ne(0) & ef.Eq(0);
                    var significand = k.Select(subnormal, mf, mf | k.UInt(1).ShiftLeft(mantissa));
                    var scale = k.Select(subnormal, k.Int(1), ef.AsInt()) - fbias - mantissa;
                    kind.V = k.Select(significand.Eq(0), k.Int(0), k.Int(1));
                    k.If(significand.Ne(0), () => Normalized(u0, significand, scale));
                }));
            })));
        }

        // ---- the significand rounded at `s` bits from its bottom (s in [1, 64]): the kept bits, and whether the bits below
        // are past half (guard set and the rest not all zero) or exactly half.
        (Val Hi, Val Lo, Val Guard, Val Sticky) Rounded(Val s)
        {
            var (h, l) = Shr(sh.V, sl.V, s);
            return (h, l, Bit(sh.V, sl.V, s - 1).Ne(0), LowNonzero(sh.V, sl.V, s - 1));
        }

        // A float of `mantissa` bits, `bias` and subnormals or not: the finite value's code to nearest, ties to the even code
        // (its sign apart; past the range above the largest finite code).
        Val FloatCode(Val mantissa, Val bias, Val subnormals, int exponentBits)
        {
            var code = k.Local(u0);
            var least = k.Select(subnormals, 1 - bias, -bias);
            k.If(e.V < least, () => k.If(subnormals, () =>
            {
                var s = 64 - (mantissa + 1 - (least - e.V));
                k.If(s <= 64, () =>
                {
                    var (_, l, guard, sticky) = Rounded(s);
                    code.V = l + k.Select(guard & (sticky | (l & 1).Ne(0)), k.UInt(1), u0);
                });
            }), () =>
            {
                var (_, l, guard, sticky) = Rounded(63 - mantissa);
                var exponentField = k.Min(e.V + bias, k.Int(1 << exponentBits)).AsUInt();
                var before = exponentField.ShiftLeft(mantissa) + l - k.UInt(1).ShiftLeft(mantissa);
                code.V = before + k.Select(guard & (sticky | (before & 1).Ne(0)), k.UInt(1), u0);
            });
            return code.V;
        }

        void Write()
        {
            var signed = neg.V.Ne(0);
            k.If(toForm.Eq(0), () =>
            {
                // binary32, as x86's conversion
                var sign = neg.V << 31;
                k.If(kind.V.Eq(3), () => rl.V = (nh.V & k.UInt(0x80000000)) | k.UInt(0x7FC00000) | (((nh.V << 3) | (nl.V >> 29)) & 0x7FFFFF),
                    () => k.If(kind.V.Eq(2), () => rl.V = sign | k.UInt(0x7F800000),
                    () => k.If(kind.V.Eq(0), () => rl.V = sign,
                    () => rl.V = sign | k.Min(FloatCode(k.Int(23), k.Int(127), k.Bool(true), 8), k.UInt(0x7F800000)))));
            }, () => k.If(toForm.Eq(1), () =>
            {
                // binary64: every value read is one
                var sign = neg.V << 31;
                k.If(kind.V.Eq(3), () => (rh.V, rl.V) = (nh.V, nl.V),
                    () => k.If(kind.V.Eq(2), () => (rh.V, rl.V) = (sign | k.UInt(0x7FF00000), u0),
                    () => k.If(kind.V.Eq(0), () => (rh.V, rl.V) = (sign, u0), () =>
                    {
                        var normal = e.V >= -1022;
                        var (h, l) = Shr(sh.V, sl.V, 11 + k.Max(-1022 - e.V, k.Int(0)));
                        rh.V = sign | (h + k.Select(normal, (e.V + 1022).AsUInt() << 20, u0));
                        rl.V = l;
                    })));
            }, () => k.If(toForm.Eq(2), () =>
            {
                // an integer: to nearest, ties to even, held to its range (a NaN 0)
                var bits = toBytes * 8;
                var top = bits - k.Select(toSigned, k.Int(1), k.Int(0));        // past 2^top: out of range
                Val Ones(Val count) => k.Select(count <= 0, u0, k.Select(count >= 32, k.UInt(uint.MaxValue), k.UInt(1).ShiftLeft(count & 31) - 1));
                void Largest()
                {
                    // signed: the largest, or the least where negative; unsigned: all ones
                    var least = toSigned & signed;
                    rh.V = k.Select(least, k.Select(bits.Eq(64), k.UInt(0x80000000), u0), Ones(top - 32));
                    rl.V = k.Select(least, k.Select(bits.Eq(64), u0, k.UInt(1).ShiftLeft((top) & 31)), Ones(k.Min(top, k.Int(32))));
                }

                k.If(kind.V.Eq(3) | kind.V.Eq(0) | !toSigned & signed, () => (rh.V, rl.V) = (u0, u0),
                    () => k.If(kind.V.Eq(2) | e.V >= top, Largest, () => k.If(e.V < -1, () => (rh.V, rl.V) = (u0, u0), () =>
                    {
                        var s = 63 - e.V;
                        var (mh, ml) = (k.Local(sh.V), k.Local(sl.V));
                        k.If(s > 0, () =>
                        {
                            var (h, l, guard, sticky) = Rounded(s);
                            var up = guard & (sticky | (l & 1).Ne(0));
                            var low = l + k.Select(up, k.UInt(1), u0);
                            (mh.V, ml.V) = (h + k.Select(up & low.Eq(0), k.UInt(1), u0), low);
                        });
                        var over = k.Select(top >= 32, mh.V >= k.UInt(1).ShiftLeft((top - 32) & 31) & top < 64,
                            mh.V.Ne(0) | ml.V >= k.UInt(1).ShiftLeft(top & 31));
                        k.If(over, Largest, () => k.If(signed, () =>
                        {
                            var low = !ml.V + 1;
                            (rh.V, rl.V) = (!mh.V + k.Select(low.Eq(0), k.UInt(1), u0), low);
                        }, () => (rh.V, rl.V) = (mh.V, ml.V)));
                    })));
            }, () =>
            {
                // a small float, as WideNumber.Float
                var (exponent, mantissa) = (Field(to, 16, 8), Field(to, 24, 8));
                var sign = k.Select(toSigned & signed, signBit, u0);
                var odd = (largest & 1).Ne(0);
                var above = e.V > overE | e.V.Eq(overE) & (sh.V > overHi | sh.V.Eq(overHi) & sl.V > overLo);
                var tie = e.V.Eq(overE) & sh.V.Eq(overHi) & sl.V.Eq(overLo);
                var hasOverflow = (flags & 1).Ne(0);
                k.If(kind.V.Eq(3), () => rl.V = nanCode | k.Select(Field(to, 12, 1).Ne(0), sign, u0),
                    () => k.If(!toSigned & (signed | kind.V.Eq(0)), () => rl.V = u0,
                    () => k.If(kind.V.Eq(2) | kind.V.Eq(1) & hasOverflow & (above | tie & odd), () => rl.V = k.Select(hasOverflow, infCode, largest) | sign,
                    () => k.If(kind.V.Eq(0), () => rl.V = k.Select(toSigned & signed, zeroNeg, zero),
                    () => rl.V = sign | k.Min(FloatCode(mantissa, tbias, Field(to, 9, 1).Ne(0), 8), largest)))));
            })));
        }

        // An invocation a word of y (8-byte values: a value): its values converted, a partial last word keeping its bytes.
        var per = k.Select(toBytes < 8, k.Int(4) / toBytes, k.Int(1));
        var units = k.Select(toBytes.Eq(8), n, (n * toBytes + 3) / 4);
        Grid(k, units, unit =>
        {
            var word = k.Local(u0);
            var first = unit * per;
            k.If(toBytes < 8 & first + per > n, () => word.V = y.UInt(unit));
            k.For(k.Int(0), per, 1, q =>
            {
                var i = first + q;
                k.If(i < n, () =>
                {
                    var (lo, hi) = (k.Local(u0), k.Local(u0));
                    k.If(fromBytes.Eq(8), () => (lo.V, hi.V) = (x.UInt(2 * i), x.UInt(2 * i + 1)), () =>
                    {
                        var at = i.AsUInt() * fromBytes.AsUInt();
                        lo.V = k.BitFieldUExtract(x.UInt((at >> 2).AsInt()), ((at & 3) << 3).AsInt(), fromBytes * 8);
                    });
                    (rh.V, rl.V) = (u0, u0);
                    Read(lo.V, hi.V);
                    Write();
                    k.If(toBytes.Eq(8), () =>
                    {
                        y[2 * i] = rl.V;
                        y[2 * i + 1] = rh.V;
                    }, () => word.V = k.BitFieldInsert(word.V, rl.V, q * toBytes * 8, toBytes * 8));
                });
            });
            k.If(toBytes < 8, () => y[unit] = word.V);
        });
        return k.Build();
    }
}
