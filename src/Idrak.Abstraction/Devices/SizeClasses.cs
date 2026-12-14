// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;

namespace Idrak.Abstraction.Devices;

/// <summary>
/// The size classes of the devices' pools: sizes up to 15 are their own class; above, each power of two splits into 8
/// classes, a size rounded up to the next eighth of its power of two (at most 12.5 % more). A pool keeps its blocks in a
/// fixed array by class (<see cref="Of"/>), each block of its class's size (<see cref="Size"/>), so a request rounded up to
/// its class reuses any block of that class; nothing is searched.
/// </summary>
internal static class SizeClasses
{
    /// <summary>The classes of sizes up to 2^43 (a pool's array length).</summary>
    public const int Count = 8 + 8 * 40 + 1;

    /// <summary>The class of <paramref name="size"/> (0 to <see cref="Count"/> − 1 up to 2^43).</summary>
    public static int Of(long size)
    {
        if (size <= 15)
        {
            return (int)Math.Max(size, 0);
        }

        int power = BitOperations.Log2((ulong)size);                      // 2^power ≤ size < 2^(power + 1)
        long eighth = 1L << (power - 3);
        long eighths = (size + eighth - 1) >> (power - 3);                 // 8 to 16 eighths of 2^power
        if (eighths == 16)
        {
            (power, eighths) = (power + 1, 8);                            // the next power of two itself
        }

        return 8 + 8 * (power - 3) + (int)(eighths - 8);
    }

    /// <summary>The size of class <paramref name="cls"/>: what a request of that class is rounded up to.</summary>
    public static long Size(int cls) => cls < 8 ? cls : (8L + (cls - 8) % 8) << ((cls - 8) / 8);

    /// <summary>The largest class whose size is at most <paramref name="capacity"/> (where a block of that capacity is pooled).</summary>
    public static int Below(long capacity) => Of(capacity) is var cls && Size(cls) > capacity ? cls - 1 : Of(capacity);

    /// <summary><paramref name="size"/> rounded up to its class's size.</summary>
    public static long Rounded(long size) => Size(Of(size));
}
