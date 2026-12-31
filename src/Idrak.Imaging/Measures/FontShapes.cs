// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;
using System.Runtime.InteropServices;
using System.Text;

namespace Idrak.Imaging.Measures;

/// <summary>
/// The letters and digits of a number of fonts as small pictures, each a letter standing apart, to say which font a page's
/// letters look most like: every letter of the page that stands apart is held against every font's, and is most like one.
/// </summary>
internal sealed class FontShapes
{
    // A letter's picture is this many cells a side; glyphs are drawn at this many pixels an em.
    private const int Side = 16, Drawn = 64;

    // A letter of the page is known when some font has one this like it (1: the same), of nearly its shape.
    private const float Known = 0.8f, Shape = 1.35f;

    // The letters of a page compared at most, and at least; a letter lower than this many pixels shows too little.
    private const int MostLetters = 300, FewestLetters = 12, Lowest = 9;

    // The characters of a font drawn at most.
    private const int MostCharacters = 600;

    private readonly (string Family, float[] Cells, float[] Shapes)[] _fonts;

    private FontShapes((string, float[], float[])[] fonts) => _fonts = fonts;

    /// <summary>The fonts of <paramref name="folder"/>, drawn once.</summary>
    /// <exception cref="ArgumentException">The folder is not there or holds no font.</exception>
    public static FontShapes Of(string folder)
    {
        if (!Directory.Exists(folder))
        {
            throw new ArgumentException($"The fonts to compare letters with are a folder, and {folder} is none.");
        }

        var faces = FontFormats.ReadFolder(folder);
        return faces.Count == 0 ? throw new ArgumentException($"No font was read from {folder} to compare letters with.") : Of(faces);
    }

    /// <summary>The fonts <paramref name="faces"/>, drawn once.</summary>
    public static FontShapes Of(IReadOnlyList<IFontFace> faces)
    {
        var fonts = new (string, float[], float[])[faces.Count];
        Parallel.For(0, faces.Count, ComputeResources.ParallelOptions, f => fonts[f] = Draw(faces[f]));
        return new FontShapes(fonts);
    }

    /// <summary>
    /// The family most of the letters of <paramref name="ink"/> look most like, the share of them that do (how sure it is: the
    /// others look more like another font of those compared), and how like they are on the mean (1: the same); null when too
    /// few letters stand apart, or none is like any font's.
    /// </summary>
    public (string Family, double Sure, double Like)? Nearest(InkParts ink)
    {
        ReadOnlySpan<InkParts.Part> parts = ink.Parts;
        var owner = ink.Owner;
        var chosen = new List<int>();
        for (int i = 0; i < parts.Length; i++)
        {
            var p = parts[i];
            if (owner[i] < 0 && ink.IsText(i) && p.Height >= Lowest && 2 * p.Height >= ink.LetterHeight && p.Height <= 2.5 * ink.LetterHeight && p.Width <= 2.5 * p.Height)
            {
                chosen.Add(i);
            }
        }

        if (chosen.Count < FewestLetters)
        {
            return null;
        }

        if (chosen.Count > MostLetters)
        {
            chosen = [.. Enumerable.Range(0, MostLetters).Select(k => chosen[(int)((long)k * chosen.Count / MostLetters)])];
        }

        float[] cells = Pictures(ink, chosen);
        var best = new float[_fonts.Length];
        var like = new double[_fonts.Length];
        var votes = new Dictionary<string, double>(StringComparer.Ordinal);
        int known = 0;
        for (int k = 0; k < chosen.Count; k++)
        {
            var letter = cells.AsSpan(k * Side * Side, Side * Side);
            float shape = (float)parts[chosen[k]].Width / parts[chosen[k]].Height, most = 0;
            for (int f = 0; f < _fonts.Length; f++)
            {
                best[f] = Best(_fonts[f], letter, shape);
                most = Math.Max(most, best[f]);
            }

            if (most < Known)
            {
                continue;
            }

            known++;
            int same = best.Count(b => b >= most - 1e-4f);
            for (int f = 0; f < _fonts.Length; f++)
            {
                like[f] += best[f];
                if (best[f] >= most - 1e-4f)
                {
                    CollectionsMarshal.GetValueRefOrAddDefault(votes, _fonts[f].Family, out _) += 1.0 / same;
                }
            }
        }

        if (known < FewestLetters)
        {
            return null;
        }

        int nearest = 0;
        for (int f = 1; f < like.Length; f++)
        {
            nearest = like[f] > like[nearest] ? f : nearest;
        }

        return (_fonts[nearest].Family, votes.GetValueOrDefault(_fonts[nearest].Family) / known, like[nearest] / known);
    }

    private static float Best((string Family, float[] Cells, float[] Shapes) font, ReadOnlySpan<float> letter, float shape)
    {
        float best = 0;
        for (int g = 0; g < font.Shapes.Length; g++)
        {
            float ratio = font.Shapes[g] / shape;
            if (ratio is < Shape and > 1 / Shape)
            {
                best = Math.Max(best, Dot(letter, font.Cells.AsSpan(g * Side * Side, Side * Side)));
            }
        }

        return best;
    }

    private static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        var sum = Vector<float>.Zero;
        int i = 0;
        for (; i <= a.Length - Vector<float>.Count; i += Vector<float>.Count)
        {
            sum += new Vector<float>(a[i..]) * new Vector<float>(b[i..]);
        }

        float rest = Vector.Sum(sum);
        for (; i < a.Length; i++)
        {
            rest += a[i] * b[i];
        }

        return rest;
    }

    private static (string Family, float[] Cells, float[] Shapes) Draw(IFontFace face)
    {
        var fill = OutlineRasterizers.Get(OutlineRasterizers.Coverage);
        float scale = (float)Drawn / Math.Max(1, face.Metrics.UnitsPerEm);
        var cells = new List<float>();
        var shapes = new List<float>();
        var seen = new HashSet<int>();
        int drawn = 0;
        foreach (int c in TrueTypeFont.CharacterCodes(face).Where(c => Rune.IsValid(c) && Rune.IsLetterOrDigit(new Rune(c))))
        {
            int glyph = face.Glyph(c);
            if (glyph <= 0 || !seen.Add(glyph) || drawn >= MostCharacters)
            {
                continue;
            }

            var outline = face.Outline(glyph);
            var (minX, minY, maxX, maxY) = outline.Bounds();
            int width = (int)MathF.Ceiling((maxX - minX) * scale) + 4, height = (int)MathF.Ceiling((maxY - minY) * scale) + 4;
            if (outline.IsEmpty || width > 6 * Drawn || height > 6 * Drawn)
            {
                continue;
            }

            drawn++;
            var ink = new float[width * height];
            fill.Fill(outline, scale, 2 - minX * scale, 2 + maxY * scale, ink, width, height);
            var grey = new byte[ink.Length];
            for (int i = 0; i < grey.Length; i++)
            {
                grey[i] = (byte)(255 - Math.Clamp((int)(ink[i] * 255 + 0.5f), 0, 255));
            }

            // The letter's body: its dots and marks are parts of their own on a page too.
            var parts = InkParts.Find(grey, width, height, 128);
            int body = -1;
            for (int i = 0; i < parts.Parts.Length; i++)
            {
                body = body < 0 || parts.Parts[i].Ink > parts.Parts[body].Ink ? i : body;
            }

            if (body >= 0)
            {
                cells.AddRange(Pictures(parts, [body]));
                shapes.Add((float)parts.Parts[body].Width / parts.Parts[body].Height);
            }
        }

        return (FontsMeasure.FamilyOf(face.Family).Or(face.Family), [.. cells], [.. shapes]);
    }

    // Each part's ink in cells over its box, less its mean and of length 1, so that two pictures' product says how like they are.
    private static float[] Pictures(InkParts ink, List<int> chosen)
    {
        var slot = new int[ink.Parts.Length];
        for (int k = 0; k < chosen.Count; k++)
        {
            slot[chosen[k]] = k + 1;
        }

        var cells = new float[chosen.Count * Side * Side];
        foreach (ref readonly var run in ink.Runs)
        {
            int at = slot[run.Part] - 1;
            if (at < 0)
            {
                continue;
            }

            var p = ink.Parts[run.Part];
            float across = (float)Side / p.Width, down = (float)Side / p.Height;
            float x0 = (run.First - p.Left) * across, x1 = (run.End - p.Left) * across, y0 = (run.Row - p.Top) * down, y1 = y0 + down;
            for (int y = (int)y0; y < Side && y < y1; y++)
            {
                float high = Math.Min(y1, y + 1) - Math.Max(y0, y);
                for (int x = (int)x0; x < Side && x < x1; x++)
                {
                    cells[(at * Side + y) * Side + x] += high * (Math.Min(x1, x + 1) - Math.Max(x0, x));
                }
            }
        }

        for (int k = 0; k < chosen.Count; k++)
        {
            var one = cells.AsSpan(k * Side * Side, Side * Side);
            float mean = 0, length = 0;
            foreach (float v in one)
            {
                mean += v / one.Length;
            }

            foreach (ref float v in one)
            {
                v -= mean;
                length += v * v;
            }

            length = MathF.Sqrt(length);
            foreach (ref float v in one)
            {
                v = length > 0 ? v / length : 0;
            }
        }

        return cells;
    }
}
