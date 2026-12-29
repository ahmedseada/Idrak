// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Idrak.Abstraction;

// How the nearest of a set of levels is found.
internal enum LevelKind
{
    // Every whole number from the lowest level to the highest: clamped and rounded.
    Whole,

    // Levels a step apart: the same in steps.
    Even,

    // Levels with every halfway point on the border of equal cells: one look in a table of cells.
    Cells,

    // A small float format's numbers: float32's bits rounded to fewer.
    Floats,

    // Any others: found by halving.
    Any,
}

// A set of levels, ascending, made ready for the loops: how the nearest is found and which bits store it. Made once for a
// type and read by every thread.
internal sealed class LevelSet
{
    private const int MostCells = 2048;

    public LevelSet(ReadOnlySpan<float> levels, ReadOnlySpan<uint> patterns, uint? nan = null, uint? up = null, uint? down = null)
    {
        Values = levels.ToArray();
        int[] codes = MemoryMarshal.Cast<uint, int>(patterns).ToArray();
        int count = Values.Length, zero = 0;
        for (int k = 1; k < count; k++)
        {
            zero = Math.Abs(Values[k]) < Math.Abs(Values[zero]) ? k : zero;
        }

        (NaN, Up, Down) = ((int?)nan ?? codes[zero], (int?)up ?? codes[^1], (int?)down ?? codes[0]);
        double each = count > 1 ? ((double)High - Low) / (count - 1) : 1;
        (Gap, Step) = ((float)each, (float)each);
        (Levels, Patterns, Codes) = (WriterTable.Of((ReadOnlySpan<float>)Values), codes, WriterTable.Of(codes));

        Depth = Math.Max(1, 32 - BitOperations.LeadingZeroCount((uint)count - 1));
        var halves = new float[1 << Depth];
        Array.Fill(halves, float.PositiveInfinity);
        for (int k = 0; k + 1 < count; k++)
        {
            halves[k] = Values[k] / 2 + Values[k + 1] / 2;
        }

        Halves = WriterTable.Of((ReadOnlySpan<float>)halves);
        bool even = float.IsFinite(Step);
        for (int k = 0; k < count && even; k++)
        {
            even = Math.Abs(Values[k] - (Low + k * each)) <= 1e-5 * each;
        }

        Kind = LevelKind.Any;
        if (even)
        {
            Kind = Step == 1 && Low == MathF.Round(Low) ? LevelKind.Whole : LevelKind.Even;
            WholePatterns(codes, patterns);
        }
        else if (!MakeCells(codes))
        {
            FindFloats(patterns);
        }
    }

    public LevelKind Kind { get; private set; }

    public float[] Values { get; }

    public int Count => Values.Length;

    public float Low => Values[0];

    public float High => Values[^1];

    public float Top => Math.Max(-Low, High);

    // The usual distance between neighbours.
    public float Gap { get; }

    public float Step { get; }

    // The patterns of a value that is no number and of the infinities: the nearest to 0, the highest and the lowest level's
    // where the type has none of its own.
    public int NaN { get; }

    public int Up { get; }

    public int Down { get; }

    // Whole: the pattern of level q is (q + Add) & Mask.
    public bool Linear { get; private set; }

    public int Add { get; private set; }

    public int Mask { get; private set; }

    public int[] Patterns { get; }

    // The levels and their patterns by place.
    public WriterTable Levels { get; }

    public WriterTable Codes { get; }

    // Halfway points, filled up with infinities to 2^Depth.
    public WriterTable Halves { get; }

    public int Depth { get; }

    // Cells: cell c is the one round((v - FirstCell) · CellsPerUnit) gives; its level and its pattern.
    public float FirstCell { get; private set; }

    public float CellsPerUnit { get; private set; }

    public WriterTable? CellLevels { get; private set; }

    public WriterTable? CellCodes { get; private set; }

    // Floats: the numbers as a float format, and the field that gives their patterns where there are many.
    public NumberSet? Floats { get; private set; }

    public NumberField? FloatCodes { get; private set; }

    public bool SameAs(ReadOnlySpan<float> levels, ReadOnlySpan<uint> patterns) =>
        Values.AsSpan().SequenceEqual(levels) && MemoryMarshal.Cast<int, uint>(Patterns).SequenceEqual(patterns);

    private void WholePatterns(int[] codes, ReadOnlySpan<uint> patterns)
    {
        if (Kind != LevelKind.Whole)
        {
            return;
        }

        uint top = 0;
        foreach (uint p in patterns)
        {
            top = Math.Max(top, p);
        }

        int bits = Math.Max(1, 32 - BitOperations.LeadingZeroCount(top));
        (Mask, Add, Linear) = ((int)((1L << bits) - 1), codes[0] - (int)Low, true);
        for (int k = 0; k < Count; k++)
        {
            Linear &= (((int)Values[k] + Add) & Mask) == codes[k];
        }
    }

    // Cells of one width with every halfway point on a border. The widest that may do is what all halfway points are whole
    // steps of: their differences' common measure.
    private bool MakeCells(int[] codes)
    {
        float range = High - Low;
        if (!float.IsFinite(range))
        {
            return false;
        }

        double measure = 0;
        for (int k = 0; k + 2 < Count; k++)
        {
            double a = (Values[k + 2] - (double)Values[k]) / 2, b = measure;
            while (b > 1e-4 * range)
            {
                (a, b) = (b, a - Math.Floor(a / b + 1e-3) * b);
            }

            measure = a;
        }

        for (float width = (float)measure; range / width < MostCells; width /= 2)
        {
            // Cell c covers first + (c - 1/2 .. c + 1/2) · width; the first border is the first halfway point.
            float first = (Values[0] + Values[1]) / 2 - 0.5f * width;
            bool good = true;
            for (int k = 0; k + 1 < Count && good; k++)
            {
                double at = ((Values[k] + (double)Values[k + 1]) / 2 - first) / width - 0.5;
                good = Math.Abs(at - Math.Round(at)) < 1e-4;
            }

            if (!good)
            {
                continue;
            }

            int cells = (int)MathF.Ceiling((High - first) / width) + 2;
            var levels = new float[cells];
            var patterns = new int[cells];
            for (int c = 0; c < cells; c++)
            {
                double v = first + c * (double)width;
                int best = 0;
                for (int k = 1; k < Count; k++)
                {
                    best = Math.Abs(Values[k] - v) < Math.Abs(Values[best] - v) ? k : best;
                }

                (levels[c], patterns[c]) = (Values[best], codes[best]);
            }

            (Kind, FirstCell, CellsPerUnit) = (LevelKind.Cells, first, 1 / width);
            (CellLevels, CellCodes) = (WriterTable.Of((ReadOnlySpan<float>)levels), WriterTable.Of(patterns));
            return true;
        }

        return false;
    }

    private void FindFloats(ReadOnlySpan<uint> patterns)
    {
        var numbers = new NumberSet { Bits = [0], Values = Values, Patterns = patterns.ToArray() }.Shaped();
        if (numbers.IsFloat && numbers.Values[numbers.ZeroPlace] == 0 && (Low == -High || Low >= 0))
        {
            (Kind, Floats) = (LevelKind.Floats, numbers);
            FloatCodes = Count > NumberField.FewNumbers ? new NumberField(numbers, places: false) : null;
        }
    }
}
