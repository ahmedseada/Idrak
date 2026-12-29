// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;
using System.Runtime.CompilerServices;

namespace Idrak.Abstraction;

// The factor a block was brought near 1 by, a power of two, and what undoes it: a number v worked with stands for v · Size.
internal readonly struct BlockUnit<TReal>(TReal size, TReal by)
    where TReal : struct
{
    public readonly TReal Size = size, By = by;
}

// A number a block stores (a scale, an offset, a multiplier) and how it is rounded to what its bits can hold. Made once for a
// type and read by every thread.
internal sealed class NumberField
{
    // Up to these many numbers are looked up, however they are spaced.
    public const int FewNumbers = 32;

    // Sets up to this size are also walked along, a place at a time.
    public const int MostAlong = 1024;

    public const float SmallestNormal = 1.17549435e-38f;

    public enum Kind
    {
        None,
        Wide,
        Floats,
        Levels,
    }

    // `places`: also as a small set to walk along, which levels that only need their patterns do not.
    public NumberField(NumberSet numbers, bool places = true)
    {
        Numbers = numbers;
        if (!numbers.Any)
        {
            return;
        }

        if (numbers.Wide)
        {
            Form = Kind.Wide;
            return;
        }

        Steepness = numbers.Coarseness;
        float[] values = numbers.Values;
        Along = places && values.Length <= MostAlong ? new LevelSet(values, numbers.Patterns) : null;
        if (!numbers.IsFloat || values[numbers.ZeroPlace] != 0 || values.Length <= FewNumbers || values[0] != -values[^1] && values[0] < 0)
        {
            Form = Kind.Levels;
            Levels = Along ?? new LevelSet(values, numbers.Patterns);
            return;
        }

        (Form, Patterns) = (Kind.Floats, WriterTable.Of((ReadOnlySpan<uint>)numbers.Patterns));
        int zero = numbers.ZeroPlace, most = values.Length - 1 - zero;
        Linear = Enumerable.Range(0, most + 1).All(r => numbers.Patterns[zero + r] == r);
        if (Linear && numbers.Negative)
        {
            Sign = (int)(numbers.Patterns[0] ^ numbers.Patterns[^1]);
            Linear = BitOperations.IsPow2(Sign) && Enumerable.Range(1, most).All(r => numbers.Patterns[zero - r] == (r | Sign));
        }
    }

    public NumberSet Numbers { get; }

    public Kind Form { get; }

    public bool Any => Numbers.Any;

    public bool Negative => Numbers.Negative;

    // The ratio between neighbours near the top, and whether they lie further apart than a scale can be off without a loss:
    // both sides are tried then.
    public float Steepness { get; } = 1;

    public bool Coarse => Steepness > 1.002f;

    public LevelSet? Levels { get; }

    // A small set as levels to walk along, and as the levels of the number its groups share (made when one does).
    public LevelSet? Along { get; }

    // Floats: the patterns by place, or none where the pattern is the place with the sign's bit.
    public WriterTable? Patterns { get; }

    public bool Linear { get; }

    public int Sign { get; }

    public bool SameAs(NumberSet other) => Numbers.Wide == other.Wide && Numbers.Unit == other.Unit && Numbers.Values.AsSpan().SequenceEqual(other.Values)
        && Numbers.Patterns.AsSpan().SequenceEqual(other.Patterns);
}

// Rounds to a small float format's numbers and gives their patterns: float32's bits rounded to fewer, ties to even, whole
// steps below the smallest normal number.
internal readonly struct FloatRounding<TReal, TWhole>
    where TReal : struct, IWriterReal<TReal, TWhole>
    where TWhole : struct, IWriterWhole<TReal, TWhole>
{
    private readonly TReal _highest, _firstNormal, _smallest, _perSmallest;
    private readonly TWhole _half, _placeOffset, _sign, _zero;
    private readonly WriterTable? _patterns;
    private readonly int _shift;
    private readonly bool _wide, _negative;

    public FloatRounding(NumberField field)
    {
        var numbers = field.Numbers;
        (_shift, _zero, _highest) = (numbers.Shift, TWhole.Of(numbers.ZeroPlace), TReal.Of(numbers.Values[^1]));
        (_firstNormal, _smallest) = (TReal.Of(numbers.FirstNormal), TReal.Of(numbers.Smallest));
        _perSmallest = TReal.Of(Math.Min(float.MaxValue, 1 / numbers.Smallest));
        _half = TWhole.Of((1 << (_shift - 1)) - 1);
        _placeOffset = TWhole.Of((BitConverter.SingleToInt32Bits(numbers.FirstNormal) >> _shift) - numbers.NormalRank);
        (_sign, _patterns, _negative) = (TWhole.Of(field.Sign), field.Linear ? null : field.Patterns, field.Negative);

        // As wide in exponent as float32: its smallest numbers round by their bits too.
        _wide = numbers.FirstNormal <= NumberField.SmallestNormal;
        Spacing = TReal.Of(MathF.ScaleB(1, _shift - 23));
    }

    // The distance between neighbours, of the power of two below a number.
    public TReal Spacing { get; }

    // The least distance between any two.
    public TReal LeastSpacing => _wide ? TReal.Of(0) : _smallest;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public TReal Round(TReal v, out TWhole pattern)
    {
        var minus = v < TReal.Of(0);
        var size = TReal.Min(TReal.Abs(_negative ? v : TReal.Max(v, TReal.Of(0))), _highest);
        var bits = TReal.Bits(size);
        var rounded = (bits + _half + ((bits >> _shift) & TWhole.Of(1))) >> _shift;
        var number = TWhole.AsReal(rounded << _shift);
        var place = rounded - _placeOffset;
        if (!_wide)
        {
            var steps = TReal.ToWhole(size * _perSmallest);
            var small = size < _firstNormal;
            number = TReal.Pick(small, TWhole.ToReal(steps) * _smallest, number);
            place = TWhole.Pick(small, steps, place);
        }

        pattern = _patterns is null ? place | TWhole.Pick(minus, _sign, TWhole.Of(0))
            : TWhole.At(_patterns, _zero + TWhole.Pick(minus, TWhole.Of(0) - place, place));
        return _negative ? TReal.Pick(minus, number * TReal.Of(-1), number) : number;
    }
}

// A number of the block rounded to what its bits can hold, in the arithmetic of one writer.
internal sealed class Rounding<TReal, TWhole>
    where TReal : struct, IWriterReal<TReal, TWhole>
    where TWhole : struct, IWriterWhole<TReal, TWhole>
{
    private readonly NumberField _field;
    private readonly Places? _levels, _along;
    private readonly FloatRounding<TReal, TWhole> _floats;
    private readonly TReal _unit, _perUnit;

    public Rounding(NumberField field)
    {
        _field = field;
        var numbers = field.Numbers;
        _along = field.Along is { } along ? new Places(along) : null;
        switch (field.Form)
        {
            case NumberField.Kind.Wide:
                (_unit, _perUnit) = (TReal.Of(numbers.Unit), TReal.Of(1 / numbers.Unit));
                break;
            case NumberField.Kind.Levels:
                _levels = field.Levels == field.Along ? _along : new Places(field.Levels!);
                break;
            case NumberField.Kind.Floats:
                _floats = new(field);
                break;
        }
    }

    // A small set of numbers by place: the place nearest to a value, and the number and the pattern at one.
    private sealed class Places(LevelSet set)
    {
        private readonly bool _stepped = set.Kind is LevelKind.Whole or LevelKind.Even;
        private readonly NearestStep<TReal, TWhole> _step = NearestStep<TReal, TWhole>.Of(set);
        private readonly NearestAny<TReal, TWhole> _any = NearestAny<TReal, TWhole>.Of(set);

        public TWhole Nearest(TReal v) => _stepped ? _step.Place(v) : _any.Place(v);

        // `by` places from the number nearest to v, held within the set.
        public TReal Along(TReal v, int by) => _stepped
            ? TReal.Min(TReal.Max(v + TReal.Of(set.Step) * TReal.Of(by), TReal.Of(set.Low)), TReal.Of(set.High))
            : Number(Within(_any.Place(v) + TWhole.Of(by)));

        public TWhole Within(TWhole place)
        {
            place = TWhole.Pick(TWhole.Below(place, TWhole.Of(0)), TWhole.Of(0), place);
            return TWhole.Pick(TWhole.Below(TWhole.Of(set.Count - 1), place), TWhole.Of(set.Count - 1), place);
        }

        public TReal Number(TWhole place) => TReal.At(set.Levels, place);

        public TWhole Pattern(TWhole place) => TWhole.At(set.Codes, place);
    }

    public NumberField Field => _field;

    // The number stored for v, and its bits.
    public TReal Round(TReal v, in BlockUnit<TReal> unit, out TWhole pattern)
    {
        switch (_field.Form)
        {
            case NumberField.Kind.None:
                pattern = TWhole.Of(0);
                return TReal.Of(_field.Numbers.Values[0]);
            case NumberField.Kind.Wide:
                var stored = TReal.Min(TReal.Max(v * unit.Size * _perUnit, TReal.Of(-float.MaxValue)), TReal.Of(float.MaxValue));
                pattern = TReal.Bits(stored);
                return stored * _unit * unit.By;
            case NumberField.Kind.Floats:
                return _floats.Round(v * unit.Size, out pattern) * unit.By;
            default:
                var place = _levels!.Nearest(v * unit.Size);
                pattern = _levels.Pattern(place);
                return _levels.Number(place) * unit.By;
        }
    }

    // The neighbour of a number of the set: the one above it where `up`, else the one below.
    public TReal Beside(TReal v, TWhole up, in BlockUnit<TReal> unit, out TWhole pattern)
    {
        switch (_field.Form)
        {
            case NumberField.Kind.Levels:
                var place = _levels!.Within(_levels.Nearest(v * unit.Size) + TWhole.Pick(up, TWhole.Of(1), TWhole.Of(-1)));
                pattern = _levels.Pattern(place);
                return _levels.Number(place) * unit.By;
            case NumberField.Kind.Floats:
                var step = TReal.Max(TWhole.AsReal(TReal.Bits(TReal.Abs(v * unit.Size)) & TWhole.Of(0x7F800000)) * _floats.Spacing, _floats.LeastSpacing);
                return Round(v + TReal.Pick(up, step, step * TReal.Of(-1)) * unit.By, unit, out pattern);
            default:
                return Round(v, unit, out pattern);
        }
    }

    // `by` places along a small set of multipliers.
    public TReal Along(TReal v, int by) => _along!.Along(v, by);

    public TReal Near(TReal v) => _along!.Number(_along.Nearest(v));
}
