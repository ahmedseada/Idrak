// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging.Measures;

/// <summary>
/// The writing on a page: the parts of its ink that stand as letters do, each with another close beside it on its row. Letters
/// are unlike one another in width, or nearly all have such a neighbour (a typewriter's); ornaments, signs and the pieces of a
/// printed pattern are all of one size and many of them stand apart. What a page's
/// look tells of its ink is told from its writing alone.
/// </summary>
internal sealed class LookText
{
    // A letter's height, in shares of the page's: at least and at most; how far a letter's neighbour may stand, and how much of
    // the lower one's rows both share.
    private const double Low = 0.5, High = 3, Beside = 0.7, Shared = 0.5;

    // A solid spot about as wide as high is a dot (a leader's, a bullet), no letter.
    private const double Solid = 0.75;

    // How unlike the widths of letters are at least: their spread in shares of their mean; and the share of letters with a
    // neighbour that is enough by itself.
    private const double Unlike = 0.45, Joined = 0.88;

    private readonly bool[] _written;

    private LookText(int parts) => _written = new bool[parts];

    /// <summary>The height of its letters in pixels, dots left out; 0 without any.</summary>
    public int LetterHeight { get; private set; }

    /// <summary>How many letters (or joined letters) stand beside another.</summary>
    public int Count { get; private set; }

    /// <summary>Whether a part of the ink is one of them.</summary>
    public bool IsWritten(int part) => _written[part];

    /// <summary>The writing in <paramref name="ink"/>; that which runs up or down the page when it is looked for <paramref name="sideways"/>.</summary>
    public static LookText Find(LookInk ink, bool sideways = false)
    {
        var parts = ink.Parts.Parts.ToArray();
        if (sideways)
        {
            parts = Array.ConvertAll(parts, p => new InkParts.Part(p.Top, p.Left, p.Bottom, p.End, p.Ink));
        }

        int height = sideways ? ink.Width : ink.Height;
        var text = new LookText(parts.Length);
        var letters = new List<int>();
        var tall = new long[height + 1];
        long all = 0;
        for (int i = 0; i < parts.Length; i++)
        {
            var p = parts[i];
            bool dot = p.Ink >= Solid * p.Width * p.Height && 2 * Math.Min(p.Width, p.Height) >= Math.Max(p.Width, p.Height);
            if (ink.Parts.IsText(i) && !dot && Math.Max(p.Width, p.Height) > 3)
            {
                letters.Add(i);
                tall[p.Height] += p.Height;
                all += p.Height;
            }
        }

        // Half of the letters' height stands in letters at least this tall.
        long seen = 0;
        for (int h = 0; h < tall.Length && 2 * seen < all; h++)
        {
            seen += tall[h];
            text.LetterHeight = h;
        }

        int letter = text.LetterHeight;
        letters.RemoveAll(i => parts[i].Height < Low * letter || parts[i].Height > High * letter);
        if (letters.Count == 0)
        {
            return text;
        }

        // The letters by the row their middle lies in, rows a letter high, left to right: a neighbour is looked for in the
        // row itself and in those right above and below.
        var rows = new List<int>?[height / letter + 2];
        letters.Sort((a, b) => parts[a].Left != parts[b].Left ? parts[a].Left.CompareTo(parts[b].Left) : a.CompareTo(b));
        double most = Beside * letter;
        foreach (int i in letters)
        {
            var p = parts[i];
            int row = (p.Top + p.Bottom) / 2 / letter;
            for (int r = Math.Max(0, row - 1); r <= Math.Min(rows.Length - 1, row + 1); r++)
            {
                // Those before it that end near its start; a few back at the most, as they come left to right.
                var before = rows[r];
                for (int k = (before?.Count ?? 0) - 1, back = 0; k >= 0 && back < 6; k--, back++)
                {
                    var q = parts[before![k]];
                    if (p.Left - q.End <= most && Math.Min(p.Bottom, q.Bottom) - Math.Max(p.Top, q.Top) >= Shared * Math.Min(p.Height, q.Height))
                    {
                        text._written[i] = text._written[before[k]] = true;
                    }
                }
            }

            (rows[row] ??= []).Add(i);
        }

        double sum = 0, square = 0;
        foreach (int i in letters)
        {
            if (text._written[i])
            {
                double wide = parts[i].Width;
                (sum, square, text.Count) = (sum + wide, square + wide * wide, text.Count + 1);
            }
        }

        double mean = sum / Math.Max(1, text.Count), spread = Math.Sqrt(Math.Max(0, square / Math.Max(1, text.Count) - mean * mean));
        if (spread < Unlike * mean && text.Count < Joined * letters.Count)
        {
            Array.Clear(text._written);                                          // all of one width: signs or ornaments
            text.Count = 0;
        }

        return text;
    }
}
