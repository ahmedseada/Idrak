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

    /// <summary>
    /// a / b rounded to nearest (ties to even), subnormals kept: the same bits on every device. Vulkan lets a division be 2.5
    /// units in the last place off, so the device's own quotient of the mantissas is only the first guess: its remainder, exact
    /// in 32 bits because it is small, says how many units to move it and which way to round.
    /// </summary>
    public Val DivExact(Val a, Val b)
    {
        var sign = (a.AsUInt() ^ b.AsUInt()) & UInt(SignBit);
        var ((ma, ea), (mb, eb)) = (Parts(a), Parts(b));
        var less = ma < mb;
        var num = Local(Select(less, ma << 1, ma)).V;                      // num / mb in [1, 2)

        // The quotient's first 24 bits, rounded down: num · 2^23 - q · mb modulo 2^32 is the remainder itself.
        const int Hidden = (int)HiddenBit, One = 0x3F800000;
        var q = Local(Max(Min(DivRounded(num.ToFloat(), mb.ToFloat()).AsInt() - One + Hidden, Int(2 * Hidden - 1)), Int(Hidden)));
        var rest = Local((num << 23) - q.V * mb);
        for (int i = 0; i < DivisionUnits; i++)
        {
            var under = Local(rest.V < 0).V;
            (q.V, rest.V) = (Select(under, q.V - 1, q.V), Select(under, rest.V + mb, rest.V));
        }

        for (int i = 0; i < DivisionUnits; i++)
        {
            var over = Local(rest.V >= mb).V;
            (q.V, rest.V) = (Select(over, q.V + 1, q.V), Select(over, rest.V - mb, rest.V));
        }

        // Rounded once, where the result's last bit is: past the 24 for a normal result (never a tie), higher for a subnormal one.
        var exponent = 127 + ea - eb - Select(less, Int(1), Int(0));
        var drop = Max(Min(1 - exponent, Int(25)), Int(0));
        var kept = q.V.ShiftRight(drop);
        var dropped = q.V - kept.ShiftLeft(drop);
        var halfway = Int(1).ShiftLeft(Max(drop - 1, Int(0)));
        var tied = dropped.Eq(halfway);
        kept += Select(Select(drop.Eq(0), rest.V * 2 > mb, (dropped > halfway) | (tied & (rest.V.Ne(0) | (kept & 1).Ne(0)))), Int(1), Int(0));
        var bits = Select(exponent > 254, Int((int)ExponentBits), Select(exponent < 1, kept, (Max(exponent, Int(1)) << 23) + kept - Hidden));   // a carry goes into the exponent
        Val Edge(Val x) => (x.AsUInt() & UInt(ExponentBits)).Eq(UInt(ExponentBits));
        var value = Select(!NotZero(a) | Edge(b), Int(0), Select(!NotZero(b) | Edge(a), Int((int)ExponentBits), bits));
        var undefined = IsNanBits(a) | IsNanBits(b) | (!NotZero(a) & !NotZero(b)) | (Edge(a) & Edge(b));
        return (sign | Select(undefined, Int(0x7FC00000), value).AsUInt()).AsFloat();
    }

    // How far from the exact quotient, rounded down, a device's may be, in units in the last place: 2.5 allowed, and the rounding.
    private const int DivisionUnits = 4;
}
