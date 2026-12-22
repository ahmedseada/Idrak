// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging;

/// <summary>
/// Code points to glyph ids, found in two steps with nothing hashed: the code's page of 256 (an array by code / 256, as long
/// as the highest page set), then its glyph in that page. A code with no glyph reads 0, so a table holds glyphs from 1 up
/// (0 is the missing-character glyph a face answers anyway). A face's character map: built while the face is made, then
/// only read (reads need no lock once it is published).
/// </summary>
internal sealed class CodeGlyphTable
{
    private const int PageBits = 8, PageSize = 1 << PageBits;

    private int[]?[] _pages = [];

    /// <summary>The codes that have a glyph.</summary>
    public int Count { get; private set; }

    /// <summary>The glyph of <paramref name="code"/>, 0 when it has none.</summary>
    public int this[int code]
    {
        get
        {
            int page = code >> PageBits;
            return (uint)page < (uint)_pages.Length && _pages[page] is { } glyphs ? glyphs[code & (PageSize - 1)] : 0;
        }
    }

    /// <summary>Whether <paramref name="code"/> has a glyph.</summary>
    public bool Contains(int code) => this[code] != 0;

    /// <summary>Gives <paramref name="code"/> (0 or more) the glyph <paramref name="glyph"/> (1 or more), in place of any it had.</summary>
    public void Set(int code, int glyph)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(code);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(glyph);
        int page = code >> PageBits;
        if (page >= _pages.Length)
        {
            Array.Resize(ref _pages, page + 1);
        }

        var glyphs = _pages[page] ??= new int[PageSize];
        ref int slot = ref glyphs[code & (PageSize - 1)];
        Count += slot == 0 ? 1 : 0;
        slot = glyph;
    }

    /// <summary>Gives <paramref name="code"/> the glyph <paramref name="glyph"/> when it has none yet; whether it was given.</summary>
    public bool TryAdd(int code, int glyph)
    {
        if (Contains(code))
        {
            return false;
        }

        Set(code, glyph);
        return true;
    }

    /// <summary>Whether some code has the glyph <paramref name="glyph"/> (every page read: for building, not per character).</summary>
    public bool HasGlyph(int glyph)
    {
        foreach (var page in _pages)
        {
            if (page is not null && Array.IndexOf(page, glyph) >= 0)
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>The codes that have a glyph, ascending.</summary>
    public int[] Codes()
    {
        var codes = new int[Count];
        int n = 0;
        for (int page = 0; page < _pages.Length; page++)
        {
            if (_pages[page] is { } glyphs)
            {
                for (int i = 0; i < PageSize; i++)
                {
                    if (glyphs[i] != 0)
                    {
                        codes[n++] = (page << PageBits) | i;
                    }
                }
            }
        }

        return codes;
    }

    /// <summary>The glyphs of the codes, in the order of <see cref="Codes"/>.</summary>
    public IEnumerable<int> Glyphs()
    {
        foreach (var page in _pages)
        {
            if (page is not null)
            {
                foreach (int glyph in page)
                {
                    if (glyph != 0)
                    {
                        yield return glyph;
                    }
                }
            }
        }
    }

    /// <summary>A copy, so a builder can go on after a face was made from what it held.</summary>
    public CodeGlyphTable Copy() => new() { _pages = [.. _pages.Select(p => p is null ? null : (int[])p.Clone())], Count = Count };
}
