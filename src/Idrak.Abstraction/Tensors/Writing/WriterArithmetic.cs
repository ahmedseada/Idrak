// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Idrak.Abstraction;

// The arithmetic the general writer's steps are written in (GeneralBlockWriter). The steps are written once, over a kind of
// real number and a kind of whole number, and run as two things: vectors of 8 blocks side by side on the CPU (LaneReal,
// LaneWhole), and the operations of a program for devices, one block (ProgramReal, ProgramWhole). Every operation is one
// float32 operation of its own, rounded to nearest, never two fused; sums run over a block's values in order. So a block's
// bytes are the same whatever computes them.
internal interface IWriterReal<TReal, TWhole>
    where TReal : struct, IWriterReal<TReal, TWhole>
    where TWhole : struct, IWriterWhole<TReal, TWhole>
{
    static abstract TReal Of(float value);

    static abstract TReal operator +(TReal a, TReal b);

    static abstract TReal operator -(TReal a, TReal b);

    static abstract TReal operator *(TReal a, TReal b);

    static abstract TReal operator /(TReal a, TReal b);

    // Comparisons give a mask, false for a NaN.
    static abstract TWhole operator <(TReal a, TReal b);

    static abstract TWhole operator >(TReal a, TReal b);

    // a where it is below b, else b (b for a NaN).
    static abstract TReal Min(TReal a, TReal b);

    // a where it is above b, else b (b for a NaN).
    static abstract TReal Max(TReal a, TReal b);

    static abstract TReal Abs(TReal a);

    // Whether a is 0 or -0.
    static abstract TWhole IsZero(TReal a);

    // The nearest whole number, ties to even, of a value within an int's range.
    static abstract TReal Round(TReal a);

    static abstract TWhole ToWhole(TReal a);

    static abstract TWhole Bits(TReal a);

    static abstract TReal Pick(TWhole mask, TReal a, TReal b);

    // Entry from + index of a table.
    static abstract TReal At(WriterTable table, TWhole index, int from = 0);

    // Of a table of 16: the entry the lowest 3 bits of `index` name (one of the first 8), or the lowest 4.
    static abstract TReal AtEight(WriterTable table, TWhole index);

    static abstract TReal AtSixteen(WriterTable table, TWhole index);
}

internal interface IWriterWhole<TReal, TWhole>
    where TReal : struct, IWriterReal<TReal, TWhole>
    where TWhole : struct, IWriterWhole<TReal, TWhole>
{
    static abstract TWhole Of(int value);

    // The masks that hold everywhere and nowhere.
    static abstract TWhole Always { get; }

    static abstract TWhole Never { get; }

    static abstract TWhole operator +(TWhole a, TWhole b);

    static abstract TWhole operator -(TWhole a, TWhole b);

    static abstract TWhole operator *(TWhole a, TWhole b);

    // Of two whole numbers, or of two masks.
    static abstract TWhole operator &(TWhole a, TWhole b);

    static abstract TWhole operator |(TWhole a, TWhole b);

    static abstract TWhole operator ^(TWhole a, TWhole b);

    static abstract TWhole operator <<(TWhole a, int bits);

    // Zeros come in.
    static abstract TWhole operator >>(TWhole a, int bits);

    // A mask turned.
    static abstract TWhole operator ~(TWhole mask);

    static abstract TWhole Is(TWhole a, TWhole b);

    static abstract TWhole Below(TWhole a, TWhole b);

    static abstract TWhole Pick(TWhole mask, TWhole a, TWhole b);

    static abstract TReal ToReal(TWhole a);

    static abstract TReal AsReal(TWhole a);

    static abstract TWhole At(WriterTable table, TWhole index, int from = 0);

    // Whether a mask may hold in any block: work it says no to is left out. A program cannot tell, and does it.
    static abstract bool Any(TWhole mask);
}

// A choice made when a loop is compiled: whether values are weighted, whether levels are moved by an offset.
internal interface IFlag
{
    static abstract bool On { get; }
}

internal readonly struct Yes : IFlag
{
    public static bool On => true;
}

internal readonly struct No : IFlag
{
    public static bool On => false;
}

// Whether the CPU's own instructions may be used (ComputeResources.CpuVectors): the same bits either way.
internal interface ILanePath
{
    static abstract bool Native { get; }
}

internal readonly struct NativeLanes : ILanePath
{
    public static bool Native => true;
}

internal readonly struct PortableLanes : ILanePath
{
    public static bool Native => false;
}

// Numbers a step looks up: 32-bit words, whole numbers or floats. They lie where the garbage collector leaves them, as the
// CPU gathers 8 at once by address; the table belongs to the writing plan of a type, which is held while it is used.
internal sealed unsafe class WriterTable
{
    private readonly int[] _words;
    private BlockTable? _block;

    private WriterTable(ReadOnlySpan<int> words, bool real)
    {
        _words = GC.AllocateUninitializedArray<int>(Math.Max(1, words.Length), pinned: true);
        _words[0] = 0;
        words.CopyTo(_words);
        (Length, Real) = (words.Length, real);
        Wholes = (int*)Unsafe.AsPointer(ref MemoryMarshal.GetArrayDataReference(_words));
    }

    public static WriterTable Of(ReadOnlySpan<float> values) => new(MemoryMarshal.Cast<float, int>(values), real: true);

    public static WriterTable Of(ReadOnlySpan<int> values) => new(values, real: false);

    public static WriterTable Of(ReadOnlySpan<uint> values) => new(MemoryMarshal.Cast<uint, int>(values), real: false);

    public int Length { get; }

    public bool Real { get; }

    public readonly int* Wholes;

    public float* Reals => (float*)Wholes;

    // The same numbers for a device's program.
    public BlockTable Block => _block ??= Real ? new BlockTable(MemoryMarshal.Cast<int, float>(_words)) : new BlockTable((ReadOnlySpan<int>)_words);
}

// Arithmetic with results that are the same on every machine, where Math's follow the system's own library.
internal static class ExactMath
{
    // e^x, to about a unit in the last place of a double: from additions, products and one power of two.
    public static double Exp(double x)
    {
        const double Ln2High = 0.693147180369123816490, Ln2Low = 1.90821492927058770002e-10;
        if (x < -745)
        {
            return 0;
        }

        double k = Math.Round(x / 0.69314718055994530942), r = x - k * Ln2High - k * Ln2Low, term = 1, sum = 1;
        for (int i = 1; i < 24; i++)
        {
            term *= r / i;
            sum += term;
        }

        return Math.ScaleB(sum, (int)k);
    }

    // x^(k / parts) for a power of two of parts.
    public static float Root(float x, int k, int parts)
    {
        double root = x, power = 1;
        for (int p = parts; p > 1; p >>= 1)
        {
            root = Math.Sqrt(root);
        }

        for (int i = 0; i < k; i++)
        {
            power *= root;
        }

        return (float)power;
    }
}
