// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// Float operations that keep subnormals on a device that flushes them (one whose 32-bit floats read a subnormal as 0 and
// give 0 for one, and offers no mode that keeps them). The device's own operation gives the IEEE result wherever neither an
// operand nor the result is subnormal; the rest, told by integer tests on the bits, is worked out in integers or at a scale
// where nothing is subnormal, so every result is the IEEE one, to nearest with ties to even. (The device's operation runs
// first and the rest sits behind a branch almost never taken.)
internal sealed partial class KernelBuilder
{
    private const uint ExponentBits = 0x7F800000, MagnitudeBits = 0x7FFFFFFF, SignBit = 0x80000000, HiddenBit = 0x00800000;

    private Val HasNoExponent(Val x) => (x.AsUInt() & UInt(ExponentBits)).Eq(UInt(0));

    private Val NotZero(Val x) => (x.AsUInt() << 1).Ne(UInt(0));

    private Val IsNanBits(Val x) => (x.AsUInt() & UInt(MagnitudeBits)) > UInt(ExponentBits);

    private Val SignOf(Val x) => x.AsUInt() & UInt(SignBit);

    /// <summary>a[i] · b[i], each rounded alone, subnormals kept: one test for all of them.</summary>
    public Val[] MulKept(ReadOnlySpan<Val> a, ReadOnlySpan<Val> b)
    {
        var (left, right) = (a.ToArray(), b.ToArray());
        var products = new Var[left.Length];
        Val? any = null;
        for (int i = 0; i < products.Length; i++)
        {
            // A subnormal operand is read as 0: the product is 0 (or a NaN, with an infinity) though neither operand is.
            var product = MulRounded(left[i], right[i]);
            products[i] = Local(product);
            var lost = (HasNoExponent(product) | IsNanBits(product)) & NotZero(left[i]) & NotZero(right[i]);
            any = any is { } known ? known | lost : lost;
        }

        if (any is { } some)
        {
            If(some, () =>
            {
                for (int i = 0; i < products.Length; i++)
                {
                    products[i].V = MulBits(left[i], right[i], products[i].V);
                }
            });
        }

        return [.. products.Select(p => p.V)];
    }

    /// <summary>a · b rounded alone, subnormals kept.</summary>
    public Val MulKept(Val a, Val b) => MulKept([a], [b])[0];

    // |x| = mantissa · 2^exponent, the mantissa (an int) in [2^23, 2^24), for a finite x other than 0.
    private (Val Mantissa, Val Exponent) Parts(Val x)
    {
        var magnitude = x.AsInt() & (int)MagnitudeBits;
        var (exponent, fraction) = (magnitude >> 23, magnitude & (int)(HiddenBit - 1));
        var subnormal = exponent.Eq(0);
        var up = 23 - FindMsb(fraction.AsUInt()).AsInt();                  // 24 for a fraction of 0, whose value is not read
        return (Select(subnormal, fraction.ShiftLeft(up), fraction | (int)HiddenBit), Select(subnormal, Int(-149) - up, exponent - 150));
    }

    // a · b in integers, for the products a flushing device loses (small ones); `fast` is its own result, right for zeros and NaNs.
    private Val MulBits(Val a, Val b, Val fast)
    {
        var sign = (a.AsUInt() ^ b.AsUInt()) & UInt(SignBit);
        var ((ma, ea), (mb, eb)) = (Parts(a), Parts(b));

        // The 48-bit product in two 24-bit limbs, its top bit moved to the top of the high one: (high + low / 2^24) · 2^unit.
        var (a0, a1, b0, b1) = (ma & 0xFFF, ma >> 12, mb & 0xFFF, mb >> 12);
        var middle = a1 * b0 + a0 * b1;
        var bottom = a0 * b0 + ((middle & 0xFFF) << 12);
        var (low, high) = (bottom & 0xFFFFFF, a1 * b1 + (middle >> 12) + (bottom >> 24));
        var half = high < (int)HiddenBit;
        high = Select(half, (high << 1) | (low >> 23), high);
        low = Select(half, (low << 1) & 0xFFFFFF, low);
        var unit = ea + eb + 24 - Select(half, Int(1), Int(0));

        // The bits below 2^-149 dropped, to nearest with ties to even.
        var drop = Max(Min(Int(-149) - unit, Int(25)), Int(0));
        var kept = high.ShiftRight(drop);
        var rest = high - kept.ShiftLeft(drop);
        var halfway = Int(1).ShiftLeft(Max(drop - 1, Int(0)));
        var whole = drop.Eq(0);
        var above = Select(whole, low > (int)HiddenBit, (rest > halfway) | (rest.Eq(halfway) & low.Ne(0)));
        var tied = Select(whole, low.Eq((int)HiddenBit), rest.Eq(halfway) & low.Eq(0));
        kept += Select(above | (tied & (kept & 1).Ne(0)), Int(1), Int(0));
        var bits = ((Max(unit, Int(-149)) + 149) << 23) + kept;            // the hidden bit carries into the exponent
        var product = (sign | bits.AsUInt()).AsFloat();

        // A zero or a NaN as the device has it; an infinity times anything else is one.
        var infinite = (a.AsUInt() & UInt(MagnitudeBits)).Eq(UInt(ExponentBits)) | (b.AsUInt() & UInt(MagnitudeBits)).Eq(UInt(ExponentBits));
        var known = !NotZero(a) | !NotZero(b) | IsNanBits(a) | IsNanBits(b) | (!HasNoExponent(fast) & !IsNanBits(fast));
        return Select(known, fast, Select(infinite, (sign | UInt(ExponentBits)).AsFloat(), product));
    }

    /// <summary>a + b rounded alone, subnormals kept.</summary>
    public Val AddKept(Val a, Val b)
    {
        var sum = Local(AddRounded(a, b));

        // From 2^-100 on, a subnormal operand is less than half a unit of the other and changes nothing; below it, both are
        // brought 2^64 up, where the sum rounds the same way, and the result back down.
        var small = UInt(27u << 23);
        If(((a.AsUInt() & UInt(MagnitudeBits)) < small) & ((b.AsUInt() & UInt(MagnitudeBits)) < small), () => sum.V = Lower(AddRounded(Raise(a), Raise(b))));
        return sum.V;
    }

    /// <summary>a − b rounded alone, subnormals kept.</summary>
    public Val SubKept(Val a, Val b) => AddKept(a, (b.AsUInt() ^ UInt(SignBit)).AsFloat());

    // x · 2^64 for |x| < 2^-100, exact.
    private Val Raise(Val x)
    {
        var fraction = (x.AsUInt() & UInt(HiddenBit - 1)).ToFloat();
        var subnormal = (SignOf(x) | MulRounded(fraction, Float(MathF.ScaleB(1f, -85))).AsUInt()).AsFloat();
        return Select(HasNoExponent(x), subnormal, MulRounded(x, Float(MathF.ScaleB(1f, 64))));
    }

    // x · 2^-64 for a sum of two raised values: exact, since a sum below 2^-126 is a multiple of 2^-149.
    private Val Lower(Val x)
    {
        var magnitude = (x.AsUInt() & UInt(MagnitudeBits)).AsFloat();
        var normal = magnitude >= MathF.ScaleB(1f, -62);
        var units = MulRounded(Select(normal, Float(0f), magnitude), Float(MathF.ScaleB(1f, 85))).ToUInt();
        return Select(normal, MulRounded(x, Float(MathF.ScaleB(1f, -64))), (SignOf(x) | units).AsFloat());
    }

    /// <summary>a &lt; b (false for a NaN), subnormals told apart.</summary>
    public Val LessKept(Val a, Val b)
    {
        Val Order(Val x) => Select(x.AsInt() < 0, Int(int.MinValue) - x.AsInt(), x.AsInt());        // −0 and +0 at 0
        return (Order(a) < Order(b)) & !IsNanBits(a) & !IsNanBits(b);
    }

    /// <summary>a / b as the device divides, subnormals kept.</summary>
    public Val DivKept(Val a, Val b)
    {
        var quotient = Local(DivRounded(a, b));
        var divisor = (b.AsUInt() & UInt(MagnitudeBits)) >> 23;            // from 253 on its reciprocal is subnormal
        If((HasNoExponent(a) & NotZero(a)) | (divisor.Eq(UInt(0)) & NotZero(b)) | (divisor >= UInt(253)) | (HasNoExponent(quotient.V) & NotZero(a)), () =>
        {
            var sign = (a.AsUInt() ^ b.AsUInt()) & UInt(SignBit);
            var ((ma, ea), (mb, eb)) = (Parts(a), Parts(b));
            var ratio = DivRounded(ma.ToFloat(), mb.ToFloat()).AsInt();     // in (1/2, 2)
            var exponent = (ratio >> 23) + ea - eb;
            var mantissa = (ratio & (int)(HiddenBit - 1)) | (int)HiddenBit;
            var drop = Max(Min(1 - exponent, Int(25)), Int(0));
            var kept = mantissa.ShiftRight(drop);
            var rest = mantissa - kept.ShiftLeft(drop);
            var halfway = Int(1).ShiftLeft(Max(drop - 1, Int(0)));
            kept += Select(drop.Ne(0) & ((rest > halfway) | (rest.Eq(halfway) & (kept & 1).Ne(0))), Int(1), Int(0));
            var bits = Select(exponent > 254, Int((int)ExponentBits), Select(exponent < 1, kept, (exponent << 23) | (ratio & (int)(HiddenBit - 1))));
            Val Edge(Val x) => (x.AsUInt() & UInt(ExponentBits)).Eq(UInt(ExponentBits));
            var value = Select(!NotZero(a) | Edge(b), Int(0), Select(!NotZero(b) | Edge(a), Int((int)ExponentBits), bits));
            var undefined = IsNanBits(a) | IsNanBits(b) | (!NotZero(a) & !NotZero(b)) | (Edge(a) & Edge(b));
            quotient.V = (sign | Select(undefined, Int(0x7FC00000), value).AsUInt()).AsFloat();
        });
        return quotient.V;
    }
}
