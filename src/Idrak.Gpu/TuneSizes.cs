// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu;

/// <summary>
/// The size classes of measured choices. A size that follows the data (a batch, rows of a product, a sequence's length, an
/// image's height or width) is keyed by its class, not its value: work whose sizes change from step to step (lines of
/// text of every width, prompts of every length) would otherwise measure its candidates again at nearly every step. Up to
/// <see cref="Exact"/> a size is its own class (decoding and small batches choose differently at each size); above it the
/// classes are four a doubling (1, 1.25, 1.5 and 1.75 times a power of two), a size rounded up to its class, so the
/// sizes of a class are within a quarter of each other and their fastest kernel is the same as a rule. The choice is
/// still measured on the device in use, on the first shape of the class met; a later shape of the class uses it when it
/// is one of that shape's own candidates (else the formula's choice). Sizes a model fixes (channels, features, a
/// window) stay exact in the keys.
/// </summary>
internal static class TuneSizes
{
    /// <summary>Sizes up to this are their own class.</summary>
    public const int Exact = 32;

    /// <summary>The class of <paramref name="size"/>: the size itself up to <see cref="Exact"/>, else the next of 1, 1.25, 1.5 or 1.75 times a power of two.</summary>
    public static int Class(int size)
    {
        if (size <= Exact)
        {
            return size;
        }

        long power = 1L << (63 - System.Numerics.BitOperations.LeadingZeroCount((ulong)size)); // the largest power of two ≤ size
        long quarter = power / 4;
        long rounded = (size + quarter - 1) / quarter * quarter;                               // up to the next quarter of the octave
        return (int)Math.Min(rounded, int.MaxValue);
    }

    /// <summary>
    /// The place of <paramref name="size"/>'s class among the classes in order (<see cref="Class"/>: the size itself up to
    /// <see cref="Exact"/>, then four a doubling), below <see cref="ClassPlaces"/> for an int: an array's index.
    /// </summary>
    public static int ClassIndex(int size)
    {
        if (size <= Exact)
        {
            return Math.Max(size, 0);
        }

        int power = System.Numerics.BitOperations.Log2((uint)size);        // 2^power < size ≤ its class ≤ 2^(power + 1)
        long quarter = (1L << power) / 4;
        int quarters = (int)((Class(size) - (1L << power) + quarter - 1) / quarter);   // 1 to 4
        return Exact + 4 * (power - 5) + quarters;
    }

    /// <summary>How many places <see cref="ClassIndex"/> gives an int.</summary>
    public const int ClassPlaces = Exact + 4 * 26 + 5;

    /// <summary>
    /// The size classes within <paramref name="reach"/> octaves of class <paramref name="cls"/> (itself among them), in
    /// ascending order, into <paramref name="into"/>: the neighbours a measured choice may lend to (each a class Class gives,
    /// reached from the sizes between them, never searched for).
    /// </summary>
    public static void ClassesWithin(int cls, double reach, List<int> into)
    {
        into.Clear();
        if (cls <= 0)
        {
            return;
        }

        long low = Math.Max(1, (long)Math.Ceiling(cls / Math.Pow(2, reach))), high = (long)Math.Floor(cls * Math.Pow(2, reach));
        for (long size = low; size <= Math.Min(high, int.MaxValue); )
        {
            int c = Class((int)size);
            if (c >= low && c <= high)
            {
                into.Add(c);
            }

            size = (long)c + 1;                                                  // the next class starts past this one's sizes
        }
    }
}
