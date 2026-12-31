// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;
using System.Runtime.InteropServices;

namespace Idrak.Vision;

/// <summary>A stretch of ink along one row: the pixels <paramref name="X0"/> up to but not including <paramref name="X1"/> of row <paramref name="Y"/>.</summary>
internal readonly record struct InkRun(int Y, int X0, int X1)
{
    public int Length => X1 - X0;
}

/// <summary>
/// The connected pieces of a page's ink (pixels at or over a level, touching at sides or corners), kept as runs along the
/// rows instead of a label for every pixel: a page's pieces take memory for its ink, not for its paper. Pieces are
/// numbered by their first run, top to bottom and left to right.
/// </summary>
internal sealed class InkPieces
{
    private readonly InkRun[] _runs;
    private readonly int[] _starts;

    private InkPieces(InkRun[] runs, int[] starts, PixelBox[] boxes, int[] areas) => (_runs, _starts, Boxes, Areas) = (runs, starts, boxes, areas);

    /// <summary>Each piece's box.</summary>
    public PixelBox[] Boxes { get; }

    /// <summary>Each piece's pixels.</summary>
    public int[] Areas { get; }

    /// <summary>How many pieces there are.</summary>
    public int Count => Boxes.Length;

    /// <summary>The runs of <paramref name="piece"/>, top to bottom, left to right.</summary>
    public ReadOnlySpan<InkRun> Runs(int piece) => _runs.AsSpan(_starts[piece], _starts[piece + 1] - _starts[piece]);

    /// <summary>The pieces of <paramref name="ink"/> (rows of <paramref name="width"/>) at or over <paramref name="level"/> (at least 1), inside <paramref name="area"/>.</summary>
    public static InkPieces Find(ReadOnlySpan<byte> ink, int width, PixelBox area, byte level)
    {
        var runs = new List<InkRun>();
        var parent = new List<int>();
        int aboveFirst = 0, aboveLast = 0;                                     // the runs of the row above
        for (int y = area.Y; y < area.Bottom; y++)
        {
            int first = runs.Count;
            Row(ink.Slice(y * width + area.X, area.Width), level, y, area.X, runs, parent);

            // Joined to every run above it touches, corners included; both rows run left to right.
            var all = CollectionsMarshal.AsSpan(runs);
            var up = CollectionsMarshal.AsSpan(parent);
            int above = aboveFirst;
            for (int r = first; r < all.Length; r++)
            {
                while (above < aboveLast && all[above].X1 < all[r].X0)
                {
                    above++;
                }

                for (int a = above; a < aboveLast && all[a].X0 <= all[r].X1; a++)
                {
                    int p = Root(up, a), q = Root(up, r);
                    up[Math.Max(p, q)] = Math.Min(p, q);
                }
            }

            (aboveFirst, aboveLast) = (first, all.Length);
        }

        // Each run's piece, numbered as their first runs come; then the runs gathered piece by piece.
        var every = CollectionsMarshal.AsSpan(runs);
        var roots = CollectionsMarshal.AsSpan(parent);
        int count = 0;
        var piece = new int[every.Length];
        for (int r = 0; r < every.Length; r++)
        {
            int root = Root(roots, r);
            piece[r] = root == r ? count++ : piece[root];
        }

        var starts = new int[count + 1];
        foreach (int p in piece)
        {
            starts[p + 1]++;
        }

        for (int p = 0; p < count; p++)
        {
            starts[p + 1] += starts[p];
        }

        var sorted = new InkRun[every.Length];
        var next = starts.AsSpan(0, count).ToArray();
        var boxes = new PixelBox[count];
        var areas = new int[count];
        for (int r = 0; r < every.Length; r++)
        {
            int p = piece[r];
            var run = every[r];
            var box = new PixelBox(run.X0, run.Y, run.Length, 1);
            boxes[p] = areas[p] == 0 ? box : boxes[p].Union(box);
            areas[p] += run.Length;
            sorted[next[p]++] = run;
        }

        return new InkPieces(sorted, starts, boxes, areas);
    }

    // The root of `r` (the smallest run of its piece so far), the path to it halved on the way.
    private static int Root(Span<int> parent, int r)
    {
        while (parent[r] != r)
        {
            parent[r] = parent[parent[r]];
            r = parent[r];
        }

        return r;
    }

    // A row's runs: paper is passed over a vector at a time.
    private static void Row(ReadOnlySpan<byte> row, byte level, int y, int left, List<InkRun> runs, List<int> parent)
    {
        var least = new Vector<byte>(level);
        int x = 0;
        while (true)
        {
            while (x <= row.Length - Vector<byte>.Count && !Vector.GreaterThanOrEqualAny(new Vector<byte>(row[x..]), least))
            {
                x += Vector<byte>.Count;
            }

            while (x < row.Length && row[x] < level)
            {
                x++;
            }

            if (x >= row.Length)
            {
                return;
            }

            int start = x;
            while (x < row.Length && row[x] >= level)
            {
                x++;
            }

            parent.Add(runs.Count);
            runs.Add(new InkRun(y, left + start, left + x));
        }
    }
}
