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
            If(some, () => Each(products, v => MulExact(v[0], v[1]), left, right));
        }

        return [.. products.Select(p => p.V)];
    }

    /// <summary>a[i] − b, each rounded alone, subnormals kept: one test for all of them.</summary>
    public Val[] SubKept(ReadOnlySpan<Val> a, Val b)
    {
        var left = a.ToArray();
        var minus = (b.AsUInt() ^ UInt(SignBit)).AsFloat();
        var sums = new Var[left.Length];
        Val? any = null;
        for (int i = 0; i < sums.Length; i++)
        {
            sums[i] = Local(AddRounded(left[i], minus));

            // Both small (AddKept); two zeros are the device's own, and frequent (a code of 0 beside a zero point of 0).
            var lost = Small(left[i]) & ((left[i].AsUInt() | b.AsUInt()) << 1).Ne(UInt(0));
            any = any is { } known ? known | lost : lost;
        }

        if (any is { } some)
        {
            If(some & Small(b), () => Each(sums, v => Select(Small(v[0]), Lower(AddRounded(Raise(v[0]), Raise(minus))), AddRounded(v[0], minus)), left));
        }

        return [.. sums.Select(s => s.V)];
    }

    /// <summary>a · b rounded alone, subnormals kept, without a branch: for one that is almost never taken (<see cref="Guarded"/>).</summary>
    public Val MulExact(Val a, Val b) => MulBits(a, b, MulRounded(a, b));

    /// <summary>
    /// values[i] where <paramref name="plain"/>, one test for all, tells the device's own operations gave them right; else
    /// <paramref name="exact"/> of the i-th of every input, worked out again behind a branch.
    /// </summary>
    public Val[] Guarded(Val[] values, Val plain, Func<Val[], Val> exact, params Val[][] inputs)
    {
        Var[] results = [.. values.Select(Local)];
        If(!plain, () => Each(results, exact, inputs));
        return [.. results.Select(r => r.V)];
    }

    // The arrays of a loop over values (Each) by their length: one set for all loops, none within another.
    private readonly Dictionary<int, List<SharedArray>> _each = [];

    // results[i] = work(the i-th of every input), for a branch almost never taken: from a few values on as a loop over arrays,
    // its work once in the kernel. The work once a value is most of such a kernel's operations, and a driver takes seconds to
    // compile what never runs. An input that is one value throughout is read as it is.
    private void Each(Var[] results, Func<Val[], Val> work, params Val[][] inputs)
    {
        int count = results.Length;
        if (count < 4)
        {
            for (int i = 0; i < count; i++)
            {
                results[i].V = work([.. inputs.Select(input => input[i])]);
            }

            return;
        }

        if (!_each.TryGetValue(count, out var arrays))
        {
            _each[count] = arrays = [LocalArray(count)];
        }

        var held = new SharedArray?[inputs.Length];
        for (int j = 0, used = 1; j < inputs.Length; j++)
        {
            if (inputs[j].All(v => v.Id == inputs[j][0].Id))
            {
                continue;
            }

            if (used == arrays.Count)
            {
                arrays.Add(LocalArray(count));
            }

            var array = arrays[used++];
            held[j] = array;
            for (int i = 0; i < count; i++)
            {
                array[Int(i)] = inputs[j][i];
            }
        }

        var found = arrays[0];
        For(Int(0), Int(count), i => found[i] = work([.. inputs.Select((input, j) => held[j] is { } array ? array[i] : input[0])]));
        for (int i = 0; i < count; i++)
        {
            results[i].V = found[Int(i)];
        }
    }

    // |x| below 2^-100: from there on, a subnormal is less than half a unit of the other operand of a sum and changes nothing.
    private Val Small(Val x) => (x.AsUInt() & UInt(MagnitudeBits)) < UInt(27u << 23);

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
        If(Small(a) & Small(b), () => sum.V = Lower(AddRounded(Raise(a), Raise(b))));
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

    /// <summary>What a division needs of its divisor, worked out once for all that share it (a block's scale).</summary>
    public readonly struct Divisor(Val value, Val mantissa, Val exponent, Val inverse, Val zero, Val edge, Val nan)
    {
        /// <summary>The divisor.</summary>
        public Val Value { get; } = value;

        /// <summary>|value| = Mantissa · 2^Exponent, the mantissa in [2^23, 2^24).</summary>
        public Val Mantissa { get; } = mantissa;

        /// <summary>The exponent beside <see cref="Mantissa"/>.</summary>
        public Val Exponent { get; } = exponent;

        /// <summary>1 / <see cref="Mantissa"/>, as near as the device divides.</summary>
        public Val Inverse { get; } = inverse;

        /// <summary>Whether it is 0.</summary>
        public Val Zero { get; } = zero;

        /// <summary>Whether it is an infinity or a NaN.</summary>
        public Val Edge { get; } = edge;

        /// <summary>Whether it is a NaN.</summary>
        public Val Nan { get; } = nan;
    }

    /// <summary><paramref name="b"/> as a divisor (<see cref="DivExact"/>).</summary>
    public Divisor DivisorOf(Val b)
    {
        var (mantissa, exponent) = Parts(b);
        return new Divisor(b, mantissa, exponent, Local(DivRounded(Float(1f), mantissa.ToFloat())).V, !NotZero(b), IsEdge(b), IsNanBits(b));
    }

    // An infinity or a NaN.
    private Val IsEdge(Val x) => (x.AsUInt() & UInt(ExponentBits)).Eq(UInt(ExponentBits));

    /// <summary>
    /// a / b rounded to nearest (ties to even), subnormals kept: the same bits on every device. Vulkan lets a division be 2.5
    /// units in the last place off, so the device's quotient of the mantissas is only the first guess, at most 7 of the 2^23
    /// units it is counted in from the exact one (2.5 of the inverse's, twice as large at most, a product's and a conversion's
    /// rounding). Its remainder, exact in 32 bits because it is small, says how many units to move it and which way to round.
    /// </summary>
    public Val DivExact(Val a, Divisor b)
    {
        const int Hidden = (int)HiddenBit, One = 0x3F800000;
        var sign = (a.AsUInt() ^ b.Value.AsUInt()) & UInt(SignBit);
        var (ma, ea) = Parts(a);
        var less = ma < b.Mantissa;
        var num = Select(less, ma << 1, ma);                               // num / b's mantissa in [1, 2)

        // num · 2^23 - q · mantissa modulo 2^32 is the remainder itself. The nearest whole number of units in it goes to q, and one
        // step back makes what is left positive: q is the quotient's first 24 bits, rounded down.
        var guess = MulRounded(num.ToFloat(), b.Inverse).AsInt() - One + Hidden;
        var rest = (num << 23) - guess * b.Mantissa;
        var units = (MulRounded(rest.ToFloat(), b.Inverse) + 8.5f).ToInt() - 8;
        var left = rest - units * b.Mantissa;
        var under = left < 0;
        var q = guess + units - Select(under, Int(1), Int(0));
        left = Select(under, left + b.Mantissa, left);

        // Rounded once, where the result's last bit is: past the 24 for a normal result (never a tie), higher for a subnormal one.
        var exponent = 127 + ea - b.Exponent - Select(less, Int(1), Int(0));
        var drop = Max(Min(1 - exponent, Int(25)), Int(0));
        var kept = q.ShiftRight(drop);
        var dropped = q - kept.ShiftLeft(drop);
        var halfway = Int(1).ShiftLeft(Max(drop - 1, Int(0)));
        kept += Select(Select(drop.Eq(0), left * 2 > b.Mantissa, (dropped > halfway) | (dropped.Eq(halfway) & (left.Ne(0) | (kept & 1).Ne(0)))), Int(1), Int(0));
        var bits = Select(exponent > 254, Int((int)ExponentBits), Select(exponent < 1, kept, (Max(exponent, Int(1)) << 23) + kept - Hidden));   // a carry goes into the exponent
        var (zero, edge) = (!NotZero(a), IsEdge(a));
        var value = Select(zero | b.Edge, Int(0), Select(b.Zero | edge, Int((int)ExponentBits), bits));
        var undefined = IsNanBits(a) | b.Nan | (zero & b.Zero) | (edge & b.Edge);
        return (sign | Select(undefined, Int(0x7FC00000), value).AsUInt()).AsFloat();
    }
}
