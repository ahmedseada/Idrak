// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Idrak.Abstraction;

// What the codes chosen for one scale add up to, x a value, w how much it counts and q its level: Σ w x q, Σ w q², and Σ w q
// (0 where no offset is asked for).
internal struct LevelSums<TReal>
{
    public TReal XQ, QQ, Q;
}

// What they leave, d = x t - q in steps of the scale: Σ w d², Σ w d q, Σ w q².
internal struct LevelRests<TReal>
{
    public TReal DD, DQ, QQ;
}

// Of a group's values: Σ w, Σ w x, Σ w x², Σ w |x|, the value of the largest magnitude, the lowest and the highest.
internal struct GroupFacts<TReal>
{
    public TReal W, X, XX, Size, Extreme, Low, High;
}

// The writer's loops over values that are stored in one set of levels: plain arithmetic, a value after the other, in as many
// blocks at once as the arithmetic has lanes. One class for each kind of levels, made once with its constants.
internal abstract class LevelLoop<TReal, TWhole>
    where TReal : struct, IWriterReal<TReal, TWhole>
    where TWhole : struct, IWriterWhole<TReal, TWhole>
{
    public static LevelLoop<TReal, TWhole> Of(LevelSet set) => set.Kind switch
    {
        LevelKind.Whole when set.Linear => new LevelLoop<TReal, TWhole, NearestWhole<TReal, TWhole>, PatternOfWhole<TReal, TWhole>>(set),
        LevelKind.Whole => new LevelLoop<TReal, TWhole, NearestWhole<TReal, TWhole>, PatternOfWholeTable<TReal, TWhole>>(set),
        LevelKind.Even => new LevelLoop<TReal, TWhole, NearestStep<TReal, TWhole>, PatternOfStep<TReal, TWhole>>(set),
        LevelKind.Cells => new LevelLoop<TReal, TWhole, NearestCell<TReal, TWhole>, PatternOfCell<TReal, TWhole>>(set),
        LevelKind.Floats when set.FloatCodes is not null => new LevelLoop<TReal, TWhole, NearestFloat<TReal, TWhole>, PatternOfManyFloats<TReal, TWhole>>(set),
        LevelKind.Floats => new LevelLoop<TReal, TWhole, NearestFloat<TReal, TWhole>, PatternOfFloat<TReal, TWhole>>(set),
        _ => new LevelLoop<TReal, TWhole, NearestAny<TReal, TWhole>, PatternOfAny<TReal, TWhole>>(set),
    };

    public required LevelSet Set { get; init; }

    // Two scales at once: the codes nearest to x t0 and to x t1.
    public abstract void Two(ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, TReal t0, TReal t1, out LevelSums<TReal> first, out LevelSums<TReal> second);

    // The same with Σ w q, for a scale and an offset together: the codes nearest to (x - low) t + at. Σ w x q is over x itself.
    public abstract void TwoAt(ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, TReal t0, TReal low0, TReal t1, TReal low1, TReal at, out LevelSums<TReal> first, out LevelSums<TReal> second);

    // Two scales at once for fine levels: what is left, summed itself. Σ x q and Σ q² would tell it by the difference of two
    // large sums, and float32 has no digits left for that.
    public abstract void Rests(ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, TReal t0, TReal t1, out LevelRests<TReal> first, out LevelRests<TReal> second);

    // The patterns of the levels nearest to (x - low) t + at.
    public abstract void Codes(ReadOnlySpan<TReal> x, TReal t, TReal low, TReal at, Span<TWhole> to);
}

// Compiled optimized at their first call, as a type's first write is often its only one.
internal sealed class LevelLoop<TReal, TWhole, TNearest, TPattern> : LevelLoop<TReal, TWhole>
    where TReal : struct, IWriterReal<TReal, TWhole>
    where TWhole : struct, IWriterWhole<TReal, TWhole>
    where TNearest : struct, INearest<TNearest, TReal>
    where TPattern : struct, IPattern<TPattern, TReal, TWhole>
{
    private readonly TNearest _nearest;
    private readonly TPattern _pattern;

    [System.Diagnostics.CodeAnalysis.SetsRequiredMembers]
    public LevelLoop(LevelSet set) => (Set, _nearest, _pattern) = (set, TNearest.Of(set), TPattern.Of(set));

    public override void Two(ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, TReal t0, TReal t1, out LevelSums<TReal> first, out LevelSums<TReal> second)
    {
        if (w.IsEmpty)
        {
            Two<No>(x, w, t0, t1, out first, out second);
        }
        else
        {
            Two<Yes>(x, w, t0, t1, out first, out second);
        }
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Two<TWeighted>(ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, TReal t0, TReal t1, out LevelSums<TReal> first, out LevelSums<TReal> second)
        where TWeighted : struct, IFlag
    {
        var nearest = _nearest;
        ref TReal from = ref MemoryMarshal.GetReference(x), weights = ref MemoryMarshal.GetReference(w);
        TReal zero = TReal.Of(0), b0 = zero, c0 = zero, b1 = zero, c1 = zero;
        for (int i = 0; i < x.Length; i++)
        {
            var v = Unsafe.Add(ref from, i);
            var q0 = nearest.Near(v * t0);
            var q1 = nearest.Near(v * t1);
            if (TWeighted.On)
            {
                var a = Unsafe.Add(ref weights, i);
                v = v * a;
                b0 += v * q0;
                c0 += a * q0 * q0;
                b1 += v * q1;
                c1 += a * q1 * q1;
            }
            else
            {
                b0 += v * q0;
                c0 += q0 * q0;
                b1 += v * q1;
                c1 += q1 * q1;
            }
        }

        first.XQ = b0;
        first.QQ = c0;
        first.Q = zero;
        second.XQ = b1;
        second.QQ = c1;
        second.Q = zero;
    }

    public override void TwoAt(ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, TReal t0, TReal low0, TReal t1, TReal low1, TReal at, out LevelSums<TReal> first, out LevelSums<TReal> second)
    {
        if (w.IsEmpty)
        {
            TwoAt<No>(x, w, t0, low0, t1, low1, at, out first, out second);
        }
        else
        {
            TwoAt<Yes>(x, w, t0, low0, t1, low1, at, out first, out second);
        }
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void TwoAt<TWeighted>(ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, TReal t0, TReal low0, TReal t1, TReal low1, TReal at, out LevelSums<TReal> first, out LevelSums<TReal> second)
        where TWeighted : struct, IFlag
    {
        var nearest = _nearest;
        ref TReal from = ref MemoryMarshal.GetReference(x), weights = ref MemoryMarshal.GetReference(w);
        TReal zero = TReal.Of(0), b0 = zero, c0 = zero, s0 = zero, b1 = zero, c1 = zero, s1 = zero;
        for (int i = 0; i < x.Length; i++)
        {
            var v = Unsafe.Add(ref from, i);
            var q0 = nearest.Near((v - low0) * t0 + at);
            var q1 = nearest.Near((v - low1) * t1 + at);
            if (TWeighted.On)
            {
                var a = Unsafe.Add(ref weights, i);
                v = v * a;
                b0 += v * q0;
                s0 += a * q0;
                c0 += a * q0 * q0;
                b1 += v * q1;
                s1 += a * q1;
                c1 += a * q1 * q1;
            }
            else
            {
                b0 += v * q0;
                s0 += q0;
                c0 += q0 * q0;
                b1 += v * q1;
                s1 += q1;
                c1 += q1 * q1;
            }
        }

        first.XQ = b0;
        first.QQ = c0;
        first.Q = s0;
        second.XQ = b1;
        second.QQ = c1;
        second.Q = s1;
    }

    public override void Rests(ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, TReal t0, TReal t1, out LevelRests<TReal> first, out LevelRests<TReal> second)
    {
        if (w.IsEmpty)
        {
            Rests<No>(x, w, t0, t1, out first, out second);
        }
        else
        {
            Rests<Yes>(x, w, t0, t1, out first, out second);
        }
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Rests<TWeighted>(ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, TReal t0, TReal t1, out LevelRests<TReal> first, out LevelRests<TReal> second)
        where TWeighted : struct, IFlag
    {
        var nearest = _nearest;
        ref TReal from = ref MemoryMarshal.GetReference(x), weights = ref MemoryMarshal.GetReference(w);
        TReal zero = TReal.Of(0), e0 = zero, g0 = zero, c0 = zero, e1 = zero, g1 = zero, c1 = zero;
        for (int i = 0; i < x.Length; i++)
        {
            var v = Unsafe.Add(ref from, i);
            TReal v0 = v * t0, v1 = v * t1, q0 = nearest.Near(v0), q1 = nearest.Near(v1), d0 = v0 - q0, d1 = v1 - q1;
            if (TWeighted.On)
            {
                var a = Unsafe.Add(ref weights, i);
                TReal a0 = a * d0, a1 = a * d1;
                e0 += a0 * d0;
                g0 += a0 * q0;
                c0 += a * q0 * q0;
                e1 += a1 * d1;
                g1 += a1 * q1;
                c1 += a * q1 * q1;
            }
            else
            {
                e0 += d0 * d0;
                g0 += d0 * q0;
                c0 += q0 * q0;
                e1 += d1 * d1;
                g1 += d1 * q1;
                c1 += q1 * q1;
            }
        }

        first.DD = e0;
        first.DQ = g0;
        first.QQ = c0;
        second.DD = e1;
        second.DQ = g1;
        second.QQ = c1;
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public override void Codes(ReadOnlySpan<TReal> x, TReal t, TReal low, TReal at, Span<TWhole> to)
    {
        var pattern = _pattern;
        to = to[..x.Length];
        ref TReal from = ref MemoryMarshal.GetReference(x);
        ref TWhole codes = ref MemoryMarshal.GetReference(to);
        for (int i = 0; i < x.Length; i++)
        {
            Unsafe.Add(ref codes, i) = pattern.Pattern((Unsafe.Add(ref from, i) - low) * t + at);
        }
    }
}

// What a group's values add up to.
internal static class GroupLoops<TReal, TWhole>
    where TReal : struct, IWriterReal<TReal, TWhole>
    where TWhole : struct, IWriterWhole<TReal, TWhole>
{
    public static void Facts(ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, out GroupFacts<TReal> facts)
    {
        if (w.IsEmpty)
        {
            Facts<No>(x, w, out facts);
        }
        else
        {
            Facts<Yes>(x, w, out facts);
        }
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Facts<TWeighted>(ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, out GroupFacts<TReal> facts)
        where TWeighted : struct, IFlag
    {
        ref TReal from = ref MemoryMarshal.GetReference(x), weights = ref MemoryMarshal.GetReference(w);
        TReal zero = TReal.Of(0), sw = zero, sx = zero, sxx = zero, size = zero, low = TReal.Of(float.PositiveInfinity), high = TReal.Of(float.NegativeInfinity);
        for (int i = 0; i < x.Length; i++)
        {
            var v = Unsafe.Add(ref from, i);
            low = TReal.Min(low, v);
            high = TReal.Max(high, v);
            var a = TReal.Abs(v);
            if (TWeighted.On)
            {
                var g = Unsafe.Add(ref weights, i);
                var gv = g * v;
                sw += g;
                sx += gv;
                sxx += gv * v;
                size += g * a;
            }
            else
            {
                sx += v;
                sxx += v * v;
                size += a;
            }
        }

        facts.W = TWeighted.On ? sw : TReal.Of(x.Length);
        facts.X = sx;
        facts.XX = sxx;
        facts.Size = size;
        facts.Extreme = TReal.Pick(zero - low > high, low, high);
        facts.Low = low;
        facts.High = high;
    }

    // Of those only the value of the largest magnitude, the lowest and the highest; the rest 0.
    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Extremes(ReadOnlySpan<TReal> x, out GroupFacts<TReal> facts)
    {
        ref TReal from = ref MemoryMarshal.GetReference(x);
        TReal zero = TReal.Of(0), low = TReal.Of(float.PositiveInfinity), high = TReal.Of(float.NegativeInfinity);
        for (int i = 0; i < x.Length; i++)
        {
            var v = Unsafe.Add(ref from, i);
            low = TReal.Min(low, v);
            high = TReal.Max(high, v);
        }

        facts.W = facts.X = facts.XX = facts.Size = zero;
        facts.Extreme = TReal.Pick(zero - low > high, low, high);
        facts.Low = low;
        facts.High = high;
    }
}
