// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace Idrak.Abstraction;

// The numbers a System.Random of the same seed gives, made many at a time: each is the difference of the ones 55 and 34 before
// it (Knuth's subtractive method), so eight follow at once. What is found of a type from random blocks then costs little to draw
// and is the same on every machine and runtime.
internal sealed class SeededNumbers
{
    private const int Far = 55, Near = 34, Made = 1024;

    // The last ones made before, then those being given.
    private readonly int[] _x = new int[Far + Made];
    private int _next = Far + Made;

    public SeededNumbers(int seed)
    {
        // The table Knuth's method starts from: x[k] is place k + 1 of it.
        Span<int> x = _x.AsSpan(Made, Far);
        int last = 161803398 - Math.Abs(seed), next = 1;
        x[Far - 1] = last;
        for (int i = 1, at = 0; i < Far; i++)
        {
            at = (at + 21) % Far;
            x[at - 1] = next;
            next = Within(last - next);
            last = x[at - 1];
        }

        for (int k = 1; k < 5; k++)
        {
            for (int i = 0; i < Far; i++)
            {
                x[i] = Within(x[i] - x[(i + 31) % Far]);
            }
        }

        static int Within(int v) => v < 0 ? v + int.MaxValue : v;
    }

    // A number from 0 to int.MaxValue - 1.
    private int One()
    {
        if (_next == _x.Length)
        {
            More();
        }

        return _x[_next++];
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void More()
    {
        Array.Copy(_x, Made, _x, 0, Far);
        ref int x = ref MemoryMarshal.GetArrayDataReference(_x);
        var most = Vector256.Create(int.MaxValue);
        for (int i = Far; i < Far + Made; i += 8)
        {
            var v = Vector256.LoadUnsafe(ref x, (nuint)(i - Far)) - Vector256.LoadUnsafe(ref x, (nuint)(i - Near));
            v += Vector256.Equals(v, most);
            v += Vector256.LessThan(v, Vector256<int>.Zero) & most;
            v.StoreUnsafe(ref x, (nuint)i);
        }

        _next = Far;
    }

    private double Part() => One() * (1.0 / int.MaxValue);

    /// <summary>A whole number from 0 to one below <paramref name="count"/>.</summary>
    public int Next(int count) => (int)(Part() * count);

    /// <summary>A number from 0 to below 1.</summary>
    public float NextSingle()
    {
        while (true)
        {
            float part = (float)Part();
            if (part < 1)
            {
                return part;
            }
        }
    }

    /// <summary>So many random bits.</summary>
    public uint Pattern(int bits)
    {
        if (bits == 0)
        {
            return 0;
        }

        ulong low = (uint)Next(1 << 22), middle = (uint)Next(1 << 22), high = (uint)Next(1 << 20);
        return (uint)((low | middle << 22 | high << 44) >> (64 - bits));
    }

    /// <summary>Fills <paramref name="bytes"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void NextBytes(Span<byte> bytes)
    {
        for (int i = 0; i < bytes.Length;)
        {
            if (_next == _x.Length)
            {
                More();
            }

            int count = Math.Min(bytes.Length - i, _x.Length - _next), k = 0;
            ref int x = ref _x[_next];
            for (; k + 32 <= count; k += 32)
            {
                nuint at = (nuint)k;
                var some = Vector256.Narrow(Vector256.LoadUnsafe(ref x, at), Vector256.LoadUnsafe(ref x, at + 8));
                var more = Vector256.Narrow(Vector256.LoadUnsafe(ref x, at + 16), Vector256.LoadUnsafe(ref x, at + 24));
                Vector256.Narrow(some, more).AsByte().CopyTo(bytes[(i + k)..]);
            }

            for (; k < count; k++)
            {
                bytes[i + k] = (byte)Unsafe.Add(ref x, k);
            }

            _next += count;
            i += count;
        }
    }

    /// <summary>Sets each of the bits to one drawn for it, in their order.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void Into(Span<byte> block, BitPlaces places)
    {
        foreach (int place in places.Places)
        {
            if (place >= 0)
            {
                int bit = (int)((uint)One() >> 30) << (place & 7);
                block[place >> 3] = (byte)(block[place >> 3] & ~(1 << (place & 7)) | bit);
                continue;
            }

            // Eight bits of one byte: a number is the drawn bit where it is half of the largest or more.
            if (_x.Length - _next >= 8)
            {
                block[~place] = (byte)(Vector256.Create(_x, _next) << 1).ExtractMostSignificantBits();
                _next += 8;
                continue;
            }

            int all = 0;
            for (int k = 0; k < 8; k++)
            {
                all |= (int)((uint)One() >> 30) << k;
            }

            block[~place] = (byte)all;
        }
    }
}

// Bits of a block in an order: those of whole bytes by the byte.
internal readonly struct BitPlaces
{
    public BitPlaces(ReadOnlySpan<int> bits)
    {
        var places = new List<int>(bits.Length / 8 + 8);
        for (int i = 0; i < bits.Length;)
        {
            bool whole = (bits[i] & 7) == 0 && i + 8 <= bits.Length;
            for (int k = 1; k < 8 && whole; k++)
            {
                whole = bits[i + k] == bits[i] + k;
            }

            places.Add(whole ? ~(bits[i] >> 3) : bits[i]);
            i += whole ? 8 : 1;
        }

        (Places, Count) = ([.. places], bits.Length);
    }

    /// <summary>A bit's place, or the complement of a whole byte's.</summary>
    public int[] Places { get; }

    /// <summary>How many bits.</summary>
    public int Count { get; }
}
