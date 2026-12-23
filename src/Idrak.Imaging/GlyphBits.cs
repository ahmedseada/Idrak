// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;

namespace Idrak.Imaging;

/// <summary>
/// A set of glyph ids below a bound (a font's glyph count): a bit per glyph and how many are set, walked in ascending
/// order. What a subset keeps and what each layout lookup was run on.
/// </summary>
internal sealed class GlyphBits
{
    private readonly ulong[] _words;

    /// <summary>An empty set of the glyphs below <paramref name="bound"/>.</summary>
    public GlyphBits(int bound)
    {
        Bound = bound;
        _words = new ulong[(bound + 63) >> 6];
    }

    /// <summary>The ids the set can hold: 0 to this less 1.</summary>
    public int Bound { get; }

    /// <summary>The number of glyphs in the set.</summary>
    public int Count { get; private set; }

    /// <summary>Whether <paramref name="glyph"/> is in the set (an id outside the bound never is).</summary>
    public bool Contains(int glyph) => (uint)glyph < (uint)Bound && (_words[glyph >> 6] & (1UL << glyph)) != 0;

    /// <summary>Adds <paramref name="glyph"/> (below the bound); false when it was there.</summary>
    public bool Add(int glyph)
    {
        ref ulong word = ref _words[glyph >> 6];
        ulong bit = 1UL << glyph;
        if ((word & bit) != 0)
        {
            return false;
        }

        word |= bit;
        Count++;
        return true;
    }

    /// <summary>Empties the set.</summary>
    public void Clear()
    {
        Array.Clear(_words);
        Count = 0;
    }

    /// <summary>Whether every glyph of <paramref name="glyphs"/> is in the set.</summary>
    public bool HoldsAll(ReadOnlySpan<int> glyphs)
    {
        foreach (int glyph in glyphs)
        {
            if (!Contains(glyph))
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>Adds every glyph of <paramref name="glyphs"/> (each below the bound).</summary>
    public void AddAll(ReadOnlySpan<int> glyphs)
    {
        foreach (int glyph in glyphs)
        {
            Add(glyph);
        }
    }

    /// <summary>The glyphs, ascending.</summary>
    public int[] ToArray()
    {
        var glyphs = new int[Count];
        int k = 0;
        foreach (int glyph in this)
        {
            glyphs[k++] = glyph;
        }

        return glyphs;
    }

    /// <summary>Walks the glyphs in ascending order.</summary>
    public Enumerator GetEnumerator() => new(_words);

    /// <summary>The glyphs of a set in ascending order (the set must not change while it walks).</summary>
    public struct Enumerator(ulong[] words)
    {
        private int _word = -1;
        private ulong _bits;

        /// <summary>The glyph walked to.</summary>
        public int Current { get; private set; }

        /// <summary>Walks to the next glyph; false past the last.</summary>
        public bool MoveNext()
        {
            while (_bits == 0)
            {
                if (++_word >= words.Length)
                {
                    return false;
                }

                _bits = words[_word];
            }

            Current = (_word << 6) + BitOperations.TrailingZeroCount(_bits);
            _bits &= _bits - 1;
            return true;
        }
    }
}
