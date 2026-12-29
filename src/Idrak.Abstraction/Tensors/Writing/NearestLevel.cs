// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;

namespace Idrak.Abstraction;

// The level of a set nearest to a value given in the levels' own units, with what that takes spread over the lanes (or as a
// program's constants): one of these for each LevelKind, so a loop is compiled for each.
internal interface INearest<TSelf, TReal>
    where TSelf : struct, INearest<TSelf, TReal>
{
    static abstract TSelf Of(LevelSet set);

    TReal Near(TReal v);
}

// The bits that store the level nearest to a value.
internal interface IPattern<TSelf, TReal, TWhole>
    where TSelf : struct, IPattern<TSelf, TReal, TWhole>
{
    static abstract TSelf Of(LevelSet set);

    TWhole Pattern(TReal v);
}

internal readonly struct NearestWhole<TReal, TWhole>(TReal low, TReal high) : INearest<NearestWhole<TReal, TWhole>, TReal>
    where TReal : struct, IWriterReal<TReal, TWhole>
    where TWhole : struct, IWriterWhole<TReal, TWhole>
{
    private readonly TReal _low = low, _high = high;

    public static NearestWhole<TReal, TWhole> Of(LevelSet set) => new(TReal.Of(set.Low), TReal.Of(set.High));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public TReal Near(TReal v) => TReal.Round(TReal.Min(TReal.Max(v, _low), _high));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public TWhole Place(TReal v) => TReal.ToWhole(TReal.Min(TReal.Max(v, _low), _high));
}

internal readonly struct NearestStep<TReal, TWhole>(TReal first, TReal perUnit, TReal last, TReal step) : INearest<NearestStep<TReal, TWhole>, TReal>
    where TReal : struct, IWriterReal<TReal, TWhole>
    where TWhole : struct, IWriterWhole<TReal, TWhole>
{
    private readonly TReal _first = first, _perUnit = perUnit, _last = last, _step = step;

    public static NearestStep<TReal, TWhole> Of(LevelSet set) => new(TReal.Of(set.Low), TReal.Of(1 / set.Step), TReal.Of(set.Count - 1f), TReal.Of(set.Step));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public TReal Near(TReal v) => TReal.Round(TReal.Min(TReal.Max((v - _first) * _perUnit, TReal.Of(0)), _last)) * _step + _first;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public TWhole Place(TReal v) => TReal.ToWhole(TReal.Min(TReal.Max((v - _first) * _perUnit, TReal.Of(0)), _last));
}

internal readonly struct NearestCell<TReal, TWhole>(TReal first, TReal perUnit, TReal last, WriterTable levels) : INearest<NearestCell<TReal, TWhole>, TReal>
    where TReal : struct, IWriterReal<TReal, TWhole>
    where TWhole : struct, IWriterWhole<TReal, TWhole>
{
    private readonly TReal _first = first, _perUnit = perUnit, _last = last;
    private readonly WriterTable _levels = levels;

    public static NearestCell<TReal, TWhole> Of(LevelSet set) => new(TReal.Of(set.FirstCell), TReal.Of(set.CellsPerUnit), TReal.Of(set.CellLevels!.Length - 1f), set.CellLevels);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public TReal Near(TReal v) => TReal.At(_levels, Place(v));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public TWhole Place(TReal v) => TReal.ToWhole(TReal.Min(TReal.Max((v - _first) * _perUnit, TReal.Of(0)), _last));
}

// A small float format's number: float32's bits rounded to fewer, ties to even; whole steps below its smallest normal one.
internal readonly struct NearestFloat<TReal, TWhole> : INearest<NearestFloat<TReal, TWhole>, TReal>
    where TReal : struct, IWriterReal<TReal, TWhole>
    where TWhole : struct, IWriterWhole<TReal, TWhole>
{
    private readonly TReal _high, _firstNormal, _smallest, _perSmallest;
    private readonly TWhole _half;
    private readonly int _shift;

    private NearestFloat(NumberSet floats, float high)
    {
        // As wide in exponent as float32: its smallest numbers round by their bits too.
        bool wide = floats.FirstNormal <= NumberField.SmallestNormal;
        (_shift, _half, _high) = (floats.Shift, TWhole.Of((1 << (floats.Shift - 1)) - 1), TReal.Of(high));
        (_firstNormal, _smallest, _perSmallest) = (TReal.Of(wide ? 0 : floats.FirstNormal), TReal.Of(wide ? 1 : floats.Smallest), TReal.Of(wide ? 1 : 1 / floats.Smallest));
    }

    public static NearestFloat<TReal, TWhole> Of(LevelSet set) => new(set.Floats!, set.High);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public TReal Near(TReal v)
    {
        var sign = TReal.Bits(v) & TWhole.Of(int.MinValue);
        var size = TReal.Min(TReal.Abs(v), _high);
        var bits = TReal.Bits(size);
        var normal = TWhole.AsReal(((bits + _half + ((bits >> _shift) & TWhole.Of(1))) >> _shift) << _shift);
        var small = TReal.Round(size * _perSmallest) * _smallest;
        return TWhole.AsReal(TReal.Bits(TReal.Pick(size < _firstNormal, small, normal)) | sign);
    }
}

internal readonly struct NearestAny<TReal, TWhole>(WriterTable levels, WriterTable halves, int depth) : INearest<NearestAny<TReal, TWhole>, TReal>
    where TReal : struct, IWriterReal<TReal, TWhole>
    where TWhole : struct, IWriterWhole<TReal, TWhole>
{
    public static NearestAny<TReal, TWhole> Of(LevelSet set) => new(set.Levels, set.Halves, set.Depth);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public TReal Near(TReal v) => TReal.At(levels, Place(v));

    // How many halfway points lie below: found by halving, as many steps for every value.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public TWhole Place(TReal v)
    {
        var at = TWhole.Of(0);
        for (int step = 1 << (depth - 1); step > 0; step >>= 1)
        {
            at = TWhole.Pick(v > TReal.At(halves, at, step - 1), at + TWhole.Of(step), at);
        }

        return at;
    }
}

internal readonly struct PatternOfWhole<TReal, TWhole>(NearestWhole<TReal, TWhole> nearest, TWhole add, TWhole mask) : IPattern<PatternOfWhole<TReal, TWhole>, TReal, TWhole>
    where TReal : struct, IWriterReal<TReal, TWhole>
    where TWhole : struct, IWriterWhole<TReal, TWhole>
{
    public static PatternOfWhole<TReal, TWhole> Of(LevelSet set) => new(NearestWhole<TReal, TWhole>.Of(set), TWhole.Of(set.Add), TWhole.Of(set.Mask));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public TWhole Pattern(TReal v) => (nearest.Place(v) + add) & mask;
}

internal readonly struct PatternOfWholeTable<TReal, TWhole>(NearestWhole<TReal, TWhole> nearest, TWhole low, WriterTable codes) : IPattern<PatternOfWholeTable<TReal, TWhole>, TReal, TWhole>
    where TReal : struct, IWriterReal<TReal, TWhole>
    where TWhole : struct, IWriterWhole<TReal, TWhole>
{
    public static PatternOfWholeTable<TReal, TWhole> Of(LevelSet set) => new(NearestWhole<TReal, TWhole>.Of(set), TWhole.Of((int)set.Low), set.Codes);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public TWhole Pattern(TReal v) => TWhole.At(codes, nearest.Place(v) - low);
}

internal readonly struct PatternOfStep<TReal, TWhole>(NearestStep<TReal, TWhole> nearest, WriterTable codes) : IPattern<PatternOfStep<TReal, TWhole>, TReal, TWhole>
    where TReal : struct, IWriterReal<TReal, TWhole>
    where TWhole : struct, IWriterWhole<TReal, TWhole>
{
    public static PatternOfStep<TReal, TWhole> Of(LevelSet set) => new(NearestStep<TReal, TWhole>.Of(set), set.Codes);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public TWhole Pattern(TReal v) => TWhole.At(codes, nearest.Place(v));
}

internal readonly struct PatternOfCell<TReal, TWhole>(NearestCell<TReal, TWhole> nearest, WriterTable codes) : IPattern<PatternOfCell<TReal, TWhole>, TReal, TWhole>
    where TReal : struct, IWriterReal<TReal, TWhole>
    where TWhole : struct, IWriterWhole<TReal, TWhole>
{
    public static PatternOfCell<TReal, TWhole> Of(LevelSet set) => new(NearestCell<TReal, TWhole>.Of(set), set.CellCodes!);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public TWhole Pattern(TReal v) => TWhole.At(codes, nearest.Place(v));
}

internal readonly struct PatternOfFloat<TReal, TWhole>(NearestFloat<TReal, TWhole> nearest, NearestAny<TReal, TWhole> among, WriterTable codes) : IPattern<PatternOfFloat<TReal, TWhole>, TReal, TWhole>
    where TReal : struct, IWriterReal<TReal, TWhole>
    where TWhole : struct, IWriterWhole<TReal, TWhole>
{
    public static PatternOfFloat<TReal, TWhole> Of(LevelSet set) => new(NearestFloat<TReal, TWhole>.Of(set), NearestAny<TReal, TWhole>.Of(set), set.Codes);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public TWhole Pattern(TReal v) => TWhole.At(codes, among.Place(nearest.Near(v)));
}

// The same where there are many: the pattern follows from the rounded bits.
internal readonly struct PatternOfManyFloats<TReal, TWhole>(FloatRounding<TReal, TWhole> floats) : IPattern<PatternOfManyFloats<TReal, TWhole>, TReal, TWhole>
    where TReal : struct, IWriterReal<TReal, TWhole>
    where TWhole : struct, IWriterWhole<TReal, TWhole>
{
    private readonly FloatRounding<TReal, TWhole> _floats = floats;

    public static PatternOfManyFloats<TReal, TWhole> Of(LevelSet set) => new(new(set.FloatCodes!));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public TWhole Pattern(TReal v)
    {
        _floats.Round(v, out var pattern);
        return pattern;
    }
}

internal readonly struct PatternOfAny<TReal, TWhole>(NearestAny<TReal, TWhole> nearest, WriterTable codes) : IPattern<PatternOfAny<TReal, TWhole>, TReal, TWhole>
    where TReal : struct, IWriterReal<TReal, TWhole>
    where TWhole : struct, IWriterWhole<TReal, TWhole>
{
    public static PatternOfAny<TReal, TWhole> Of(LevelSet set) => new(NearestAny<TReal, TWhole>.Of(set), set.Codes);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public TWhole Pattern(TReal v) => TWhole.At(codes, nearest.Place(v));
}
