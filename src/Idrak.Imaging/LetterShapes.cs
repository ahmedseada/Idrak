// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text;
using Idrak.Imaging.Completion;

namespace Idrak.Imaging;

/// <summary>
/// Whether a font's glyphs are the letters its codes say. An embedded font's program and its document may both call a glyph
/// "G" that is none: an old font that keeps another script's letters at these codes, a subset whose codes are only numbers.
/// Each letter and digit the font has is compared with the same drawn from strokes alone (what lines across it and up it
/// cross, its proportions) and with all the others: a font of letters is nearer its own. Small letters, capitals and digits
/// are judged apart, as a font may keep the digits and not the letters; its signs are believed when all of them are.
/// </summary>
internal sealed class LetterShapes
{
    private const string Letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";

    // Over 4,048 embedded fonts, the small letters, capitals or digits that are none come to 0.08 at most and those that are
    // to 0.12 at least, all but one in a hundred, whether the font has two of them or all. One alone says too little: the
    // whole font is asked.
    private const double Least = 0.1;
    private const int Few = 2;

    private readonly bool _small, _capital, _digit;                            // whether each kind the font has is what its codes say

    private LetterShapes(bool small, bool capital, bool digit) => (_small, _capital, _digit) = (small, capital, digit);

    /// <summary>Whether every letter and digit of the font is the one its code says.</summary>
    public bool All => _small && _capital && _digit;

    /// <summary>Whether a character's glyph is what its code says, as far as the font's letters tell.</summary>
    public bool Is(int codePoint) => codePoint switch
    {
        >= '0' and <= '9' => _digit,
        _ when Rune.IsValid(codePoint) && Rune.IsLetter(new Rune(codePoint)) && codePoint < 0x250 => Rune.IsUpper(new Rune(codePoint)) ? _capital : _small,
        _ => All,
    };

    // The lines a glyph is crossed by, each way, at even steps of its box, and the shortest run of ink that counts.
    private const int Lines = 7;
    private const double Shortest = 0.02;

    private sealed record Crossed(int[] Runs, double Proportion);

    // The letters drawn with the library's own strokes, on a font that has nothing.
    private static readonly Lazy<Crossed[]> Drawn = new(static () =>
    {
        var completer = FontCompleters.Default(FontCompleters.Matched)!;
        var made = completer.Complete(new FontCompletionRequest(new NoGlyphs(), [.. Letters.Select(c => (int)c)], completer.Read(PageOptions.None))).Face;
        return [.. Letters.Select(c => Cross(made.Outline(made.Glyph(c)))!)];
    }, LazyThreadSafetyMode.ExecutionAndPublication);

    /// <summary>What the glyphs <paramref name="glyphOf"/> gives the letters and digits of <paramref name="face"/> are; letters when it gives none.</summary>
    public static LetterShapes Of(IFontFace face, Func<int, int> glyphOf)
    {
        Span<double> nearer = stackalloc double[3];
        Span<int> count = stackalloc int[3];
        nearer.Clear();
        count.Clear();
        for (int i = 0; i < Letters.Length; i++)
        {
            if (glyphOf(Letters[i]) is not (> 0 and var glyph) || Cross(face.Outline(glyph)) is not { } crossed)
            {
                continue;
            }

            double own = 0, others = 0;
            for (int k = 0; k < Letters.Length; k++)
            {
                double like = Likeness(crossed, Drawn.Value[k]);
                (own, others) = k == i ? (like, others) : (own, others + like);
            }

            int kind = char.IsAsciiDigit(Letters[i]) ? 2 : char.IsAsciiLetterUpper(Letters[i]) ? 1 : 0;
            nearer[kind] += own - (others / (Letters.Length - 1));
            count[kind]++;
        }

        int all = count[0] + count[1] + count[2];
        bool whole = all == 0 || (nearer[0] + nearer[1] + nearer[2]) / all >= Least;
        bool Are(double sum, int of) => of == 0 || (of < Few ? whole : sum / of >= Least);
        return new LetterShapes(Are(nearer[0], count[0]), Are(nearer[1], count[1]), Are(nearer[2], count[2]));
    }

    private static Crossed? Cross(GlyphOutline outline)
    {
        var shape = GlyphShape.Of(outline);
        if (shape.IsEmpty)
        {
            return null;
        }

        var box = shape.Bounds;
        double least = Shortest * Math.Max(box.Width, box.Height);
        var runs = new int[2 * Lines];
        for (int i = 0; i < Lines; i++)
        {
            double at = (i + 1) / (Lines + 1.0);
            runs[i] = shape.Runs(box.MinY + (at * box.Height)).Count(r => r.To - r.From > least);
            runs[Lines + i] = shape.Runs(box.MinX + (at * box.Width), down: true).Count(r => r.To - r.From > least);
        }

        return new Crossed(runs, box.Width / Math.Max(1, box.Height));
    }

    // From 0 to 1: the share of lines that cross as many strokes (one more or less counts for less), less for other proportions.
    private static double Likeness(Crossed a, Crossed b)
    {
        double same = 0;
        for (int i = 0; i < a.Runs.Length; i++)
        {
            same += Math.Abs(a.Runs[i] - b.Runs[i]) switch { 0 => 1, 1 => 0.4, _ => 0 };
        }

        double wider = Math.Abs(Math.Log(a.Proportion / b.Proportion));
        return same / a.Runs.Length * (wider < 0.35 ? 1 : wider < 0.8 ? 0.8 : 0.4);
    }

    // A font with nothing in it.
    private sealed class NoGlyphs : IFontFace
    {
        public string Family => "None";

        public string Style => "Regular";

        public string Format => "";

        public FontMetrics Metrics => new(1000, 800, -200, 0);

        public int GlyphCount => 1;

        public IReadOnlyList<int> Characters => [];

        public int Glyph(int codePoint) => 0;

        public int Advance(int glyph) => 0;

        public GlyphOutline Outline(int glyph) => GlyphOutline.Empty;

        public ReadOnlyMemory<byte> Table(string tag) => default;
    }
}
