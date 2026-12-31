// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Numerics;

namespace Idrak.Imaging.Measures;

/// <summary>
/// The specks on a page's paper away from any ink: dust, toner, the holes of a scanner's glass. Each is a small dark spot
/// standing alone; a spot that goes on is something else (a stain, a line, ink showing through). Rings of a hole's size in a
/// side margin, all that is seen of a punch hole through which the light shows, are counted on the way.
/// </summary>
internal sealed class LookDust : IDisposable
{
    private readonly ulong[] _seen, _dust;
    private readonly int _width, _length;

    private LookDust(int width, int height)
    {
        (_width, _length) = (width, (int)(((long)width * height + 63) / 64));
        _seen = ArrayPool<ulong>.Shared.Rent(_length);
        _dust = ArrayPool<ulong>.Shared.Rent(_length);
        _seen.AsSpan(0, _length).Clear();
        _dust.AsSpan(0, _length).Clear();
    }

    /// <summary>How many specks there are.</summary>
    public long Specks { get; private set; }

    /// <summary>The pixels one covers, the mean.</summary>
    public double Pixels { get; private set; }

    /// <summary>The blank paper looked at, in megapixels.</summary>
    public double Megapixels { get; private set; }

    /// <summary>Rings as large as a punch hole in a side margin, one under another.</summary>
    public int Rings { get; private set; }

    /// <summary>Spots that were taken for printed dots, as they stand in rows.</summary>
    public long Rows { get; private set; }

    /// <summary>The share of the specks in the four fullest of the page's sixteen parts: a stamp's or a stain's pieces lie together, dust does not. 0 for too few to say.</summary>
    public double Gathered { get; private set; }

    /// <summary>Whether a pixel is a speck's.</summary>
    public bool Covers(int x, int y)
    {
        long at = (long)y * _width + x;
        return (_dust[at >> 6] >> (int)(at & 63) & 1) != 0;
    }

    /// <summary>Gives the pages' maps back.</summary>
    public void Dispose()
    {
        ArrayPool<ulong>.Shared.Return(_seen);
        ArrayPool<ulong>.Shared.Return(_dust);
    }

    // Spots of more pixels are no specks and no rings.
    private const int Largest = 1200;

    // A speck is darker than its cell's paper by so many times the spread of the cell's own pixels.
    private const float Spreads = 5.5f;

    /// <summary>The specks darker than the paper by <paramref name="least"/> grey levels, and by more than its grain, up to <paramref name="widest"/> pixels wide, on a page whose letters are <paramref name="letter"/> pixels high, where nothing else is <paramref name="marked"/>. Where something pale is <paramref name="printed"/> on the paper, a speck is much darker than that: the print's own pieces are not.</summary>
    public static LookDust Find(ReadOnlySpan<byte> grey, LookInk ink, LookPaper paper, float least, int widest, int letter, Func<int, int, bool> marked, bool printed)
    {
        int width = ink.Width, height = ink.Height, side = paper.Side, across = paper.Across;
        var dust = new LookDust(width, height);
        var spot = new int[Largest + 1];
        var rings = new List<(double X, double Wide)>();
        long area = 0, pixels = 0;
        for (int cy = 0; cy < paper.Down; cy++)
        {
            for (int cx = 0; cx < across; cx++)
            {
                if (!IsAway(paper, cx, cy))
                {
                    continue;
                }

                area += side * side;
                float level = paper.Level[cy * across + cx], darker = Math.Max(least, Spreads * Math.Max(paper.Spread, paper.Own[cy * across + cx]));
                if (level - darker < 1)
                {
                    continue;
                }

                byte under = (byte)(level - darker);
                var limit = new Vector<byte>(under);
                for (int y = cy * side; y < (cy + 1) * side; y++)
                {
                    var row = grey.Slice(y * width + cx * side, side);
                    for (int i = 0; i < side;)
                    {
                        if (i <= side - Vector<byte>.Count && !Vector.LessThanAny(new Vector<byte>(row[i..]), limit))
                        {
                            i += Vector<byte>.Count;
                            continue;
                        }

                        for (int end = Math.Min(side, i + Vector<byte>.Count); i < end; i++)
                        {
                            if (row[i] < under && !dust.IsSeen(y * width + cx * side + i))
                            {
                                pixels += dust.Spot(grey, height, cx * side + i, y, under, (byte)Math.Max(0, level - 2 * darker), widest, spot, ink, rings, marked, printed ? (byte)(0.7f * level) : under);
                            }
                        }
                    }
                }
            }
        }

        pixels -= dust.DropLines(grey, width, height, Math.Max(4, paper.Spread));
        pixels -= dust.DropRows(4 * Math.Max(4, letter));
        dust.Gathered = dust.InFour(width, height);
        dust.Megapixels = area / 1e6;
        dust.Pixels = dust.Specks > 0 ? (double)pixels / dust.Specks : 0;
        foreach (var ring in rings)
        {
            dust.Rings = Math.Max(dust.Rings, rings.Count(r => Math.Abs(r.X - ring.X) < 0.5 * ring.Wide && Math.Abs(r.Wide - ring.Wide) < 0.25 * ring.Wide));
        }

        return dust;
    }

    private readonly List<(int Y, int X, int Pixels)> _spots = [];

    // Spots a faint line runs through, on the same row or column to both sides of them, are pieces of it: they are taken away.
    // Gives the pixels they covered.
    private long DropLines(ReadOnlySpan<byte> grey, int width, int height, float least)
    {
        long pixels = 0;
        int kept = 0;
        for (int k = 0; k < _spots.Count; k++)
        {
            var (y, x, count) = _spots[k];
            if (IsOnLine(grey, width, height, x, y, 1, width, least) || IsOnLine(grey, width, height, x, y, width, 1, least))
            {
                Specks--;
                pixels += count;
                Rows++;
            }
            else
            {
                _spots[kept++] = _spots[k];
            }
        }

        _spots.RemoveRange(kept, _spots.Count - kept);
        return pixels;
    }

    // Whether the paper beside a spot, some pixels on along `step` to both sides, is darker than that further off along
    // `across`: the darkest of three pixels at each place, as a line may climb by one.
    private static bool IsOnLine(ReadOnlySpan<byte> grey, int width, int height, int x, int y, int step, int across, float least)
    {
        const int From = 5, To = 14, Off = 7;
        if (x < To + 2 || y < To + 2 || x >= width - To - 2 || y >= height - To - 2)
        {
            return false;
        }

        int at = y * width + x;
        for (int side = -1; side <= 1; side += 2)
        {
            int line = 0, beside = 0;
            for (int t = From; t < To; t++)
            {
                int place = at + side * t * step;
                line += Math.Min(grey[place], Math.Min(grey[place - across], grey[place + across]));
                for (int off = -Off; off <= Off; off += 2 * Off)
                {
                    int away = place + off * across;
                    beside += Math.Min(grey[away], Math.Min(grey[away - across], grey[away + across]));
                }
            }

            if (0.5f * beside - line < least * (To - From))
            {
                return false;
            }
        }

        return true;
    }

    // Spots that stand in a row or a column with two others near (leaders of dots, a dotted line, a table's dots) were printed:
    // they are taken away. Gives the pixels they covered.
    private long DropRows(int near)
    {
        const int Beside = 2;
        var printed = new HashSet<(int, int)>();
        for (int way = 0; way < 2; way++)
        {
            var spots = _spots.ConvertAll(s => way == 0 ? (Line: s.Y, Along: s.X) : (Line: s.X, Along: s.Y));
            spots.Sort();
            for (int k = 0; k < spots.Count; k++)
            {
                int others = 0;
                for (int step = -1; step <= 1; step += 2)
                {
                    for (int n = k + step; n >= 0 && n < spots.Count && others < Beside && Math.Abs(spots[n].Line - spots[k].Line) <= 1; n += step)
                    {
                        others += Math.Abs(spots[n].Along - spots[k].Along) <= near ? 1 : 0;
                    }
                }

                if (others >= Beside)
                {
                    printed.Add(way == 0 ? spots[k] : (spots[k].Along, spots[k].Line));
                }
            }
        }

        long pixels = 0;
        foreach (var (y, x, count) in _spots)
        {
            if (printed.Contains((y, x)))
            {
                Specks--;
                pixels += count;
            }
        }

        Rows += _spots.RemoveAll(s => printed.Contains((s.Y, s.X)));
        return pixels;
    }

    private double InFour(int width, int height)
    {
        const int Parts = 4, Fewest = 20;
        if (_spots.Count < Fewest)
        {
            return 0;
        }

        Span<int> parts = stackalloc int[Parts * Parts];
        parts.Clear();
        foreach (var (y, x, _) in _spots)
        {
            parts[(int)((long)y * Parts / height) * Parts + (int)((long)x * Parts / width)]++;
        }

        parts.Sort();
        return (double)(parts[^1] + parts[^2] + parts[^3] + parts[^4]) / _spots.Count;
    }

    private bool IsSeen(int at) => (_seen[at >> 6] >> (at & 63) & 1) != 0;

    // The spot a pixel belongs to, all of it: counted when it is a speck; a pixel alone must be twice as dark (grain is not).
    private int Spot(ReadOnlySpan<byte> grey, int height, int x, int y, byte under, byte alone, int widest, int[] spot, LookInk ink, List<(double X, double Wide)> rings, Func<int, int, bool> marked, byte most)
    {
        int count = 1, left = x, right = x, top = y, bottom = y, darkest = 255;
        spot[0] = y * _width + x;
        _seen[spot[0] >> 6] |= 1UL << (spot[0] & 63);
        for (int next = 0; next < count && count <= Largest - 8; next++)
        {
            int at = spot[next], px = at % _width, py = at / _width;
            (left, right, top, bottom, darkest) = (Math.Min(left, px), Math.Max(right, px), Math.Min(top, py), Math.Max(bottom, py), Math.Min(darkest, grey[at]));
            for (int ny = Math.Max(0, py - 1); ny <= Math.Min(height - 1, py + 1); ny++)
            {
                for (int nx = Math.Max(0, px - 1); nx <= Math.Min(_width - 1, px + 1); nx++)
                {
                    int other = ny * _width + nx;
                    if (grey[other] < under && !IsSeen(other))
                    {
                        _seen[other >> 6] |= 1UL << (other & 63);
                        spot[count++] = other;
                    }
                }
            }
        }

        int wide = right - left + 1, high = bottom - top + 1;
        if (wide <= widest && high <= widest && (count > 1 || darkest < alone) && darkest < most && !marked((left + right) / 2, (top + bottom) / 2))
        {
            Specks++;
            _spots.Add(((top + bottom) / 2, (left + right) / 2, count));
            for (int k = 0; k < count; k++)
            {
                _dust[spot[k] >> 6] |= 1UL << (spot[k] & 63);
            }

            return count;
        }

        if (LookMarks.IsHole(ink, 0.5 * (left + right + 1), wide, high) && count > 20 && count / ((double)wide * high) is < 0.45 or (> 0.7 and < 0.92))
        {
            rings.Add((0.5 * (left + right + 1), wide));
        }

        return 0;
    }

    // A cell of clear paper with no ink in it or in any cell round it.
    private static bool IsAway(LookPaper paper, int cx, int cy)
    {
        for (int y = Math.Max(0, cy - 1); y <= Math.Min(paper.Down - 1, cy + 1); y++)
        {
            for (int x = Math.Max(0, cx - 1); x <= Math.Min(paper.Across - 1, cx + 1); x++)
            {
                if (!paper.Clear[y * paper.Across + x])
                {
                    return false;
                }
            }
        }

        return paper.Level[cy * paper.Across + cx] > 0;
    }
}
